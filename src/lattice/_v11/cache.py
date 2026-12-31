# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for Lattice's per-layer KV entries and column metadata.
"""One fitted context containing column statistics and native Lattice KV pairs."""

from collections.abc import Mapping
from enum import Enum
from itertools import count
from threading import local

import torch

from .._model import kv_cache


class Cache(Mapping):
    """Fit records each layer once. Predictions reuse a read-only context."""

    class Mode(str, Enum):
        record = "record"
        replay = "replay"

    def __init__(self):
        self._mode = self.Mode.record
        self._items = {}

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    @property
    def is_recording(self):
        return self._mode == self.Mode.record

    @property
    def is_replaying(self):
        return self._mode == self.Mode.replay

    def _record(self, key, value):
        if not self.is_recording:
            raise RuntimeError("Cannot update a frozen Lattice context")
        self._items[key] = value

    def freeze(self):
        self._mode = self.Mode.replay
        return self

    def _tensors(self):
        for value in self._items.values():
            if isinstance(value, kv_cache.KVCacheEntry):
                yield value.key
                yield value.value
            else:
                yield value

    @property
    def device(self):
        return next(self._tensors()).device

    def size(self):
        return sum(t.numel() * t.element_size() for t in self._tensors())

    def streaming_bytes(self):
        layers = [entry for key, entry in self.items() if key.startswith("icl_block.layer")]
        return self.size() - sum(entry.key.nbytes + entry.value.nbytes for entry in layers[2:])

    def _map(self, transform):
        other = type(self)()
        other._items = {key: transform(value) for key, value in self._items.items()}
        other._mode = self._mode
        return other

    def _apply_tensor(self, fn):
        def transform(value):
            if isinstance(value, kv_cache.KVCacheEntry):
                return kv_cache.KVCacheEntry(fn(value.key), fn(value.value))
            return fn(value)

        return self._map(transform)

    def to(self, device, non_blocking=False):
        return self._map(lambda item: item.to(device=device, non_blocking=non_blocking))

    def cpu(self):
        return self.to("cpu")

    def pin_memory(self):
        return self._apply_tensor(lambda t: t.pin_memory())

    def is_pinned(self):
        return all(t.is_pinned() for t in self._tensors())

    def allocate_host(self, members):
        """Allocate the final ensemble layout once, before copying any slice."""

        def allocate(t):
            shape = (members, *t.shape[1:])
            return _host_tensor(shape, t.dtype)

        return self._apply_tensor(allocate)

    def copy_batch(self, start, source):
        for dst, src in zip(self._tensors(), source._tensors(), strict=True):
            dst.narrow(0, start, len(src)).copy_(src, non_blocking=True)

    def prefetch(self, device, *, reuse):
        """Stage one request, retaining the fitted cache on the host."""
        return _StagedCache(self, device, reuse=reuse)

    def __getstate__(self):
        pinned = tuple(i for i, t in enumerate(self._tensors()) if t.is_pinned())
        return dict(_items=self._items, _mode=self._mode, _pinned_tensor_indices=pinned)

    def __setstate__(self, state):
        self._mode = state["_mode"]
        self._items = state["_items"]
        pinned = state["_pinned_tensor_indices"]
        if pinned and torch.cuda.is_available():
            indices = count()

            def restore(t):
                i = next(indices)
                if i in pinned and t.is_cpu and not t.is_pinned():
                    return _host_tensor(t.shape, t.dtype, source=t)
                return t

            self._items = self._apply_tensor(restore)._items


def _host_tensor(shape, dtype, *, source=None):
    """Keep pageable storage if the host cannot lock more memory."""
    try:
        if source is not None:
            return source.pin_memory()
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
    except (MemoryError, torch.OutOfMemoryError):
        pass
    except RuntimeError as error:
        failures = ("out of memory", "cannot allocate memory", "operation not permitted")
        if not any(msg in str(error).lower() for msg in failures):
            raise
    return source if source is not None else torch.empty(shape, dtype=dtype, device="cpu")


_streams = local()


class _StagedCache:
    """Request-local replay. Every layer consumes all members in their original order."""

    is_recording = False
    is_replaying = True

    def __init__(self, host, device, *, reuse):
        self._items = {}
        self._ready = {}
        self._compute = torch.cuda.current_stream(device)
        streams = vars(_streams).setdefault("by_device", {})
        if device not in streams:
            streams[device] = torch.cuda.Stream(device=device)
        self._transfer = streams[device]
        self._layers = {}
        with torch.cuda.stream(self._transfer):
            for key, item in host.items():
                if not reuse and key.startswith("icl_block.layer"):
                    self._layers[key] = item
                    continue
                staged = item.to(device=device, non_blocking=True)
                self._items[key] = staged
                self._ready[key] = self._transfer.record_event()
                if isinstance(staged, kv_cache.KVCacheEntry):
                    staged.key.record_stream(self._compute)
                    staged.value.record_stream(self._compute)
                else:
                    staged.record_stream(self._compute)
        self._slots = [None, None]
        self._keys = tuple(self._layers)
        if self._keys:
            self._enqueue(0)

    def _enqueue(self, index):
        key = self._keys[index]
        source = self._layers[key]
        slot = index % 2
        with torch.cuda.stream(self._transfer):
            target = self._slots[slot]
            if target is None:
                target = source.to(self._compute.device, non_blocking=True)
                target.key.record_stream(self._compute)
                target.value.record_stream(self._compute)
                self._slots[slot] = target
            else:
                # The preceding layer has finished reading this slot on the compute stream.
                self._transfer.wait_stream(self._compute)
                target.key.copy_(source.key, non_blocking=True)
                target.value.copy_(source.value, non_blocking=True)
            self._ready[key] = self._transfer.record_event()

    def __getitem__(self, key):
        if key in self._layers:
            index = self._keys.index(key)
            if key not in self._ready:
                # A smaller query chunk may restart replay after an allocation failure.
                self._enqueue(index)
            if index + 1 < len(self._keys):
                self._enqueue(index + 1)
            self._compute.wait_event(self._ready.pop(key))
            return self._slots[index % 2]
        ready = self._ready.pop(key, None)
        if ready is not None:
            self._compute.wait_event(ready)
        return self._items[key]

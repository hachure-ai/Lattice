# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for Lattice's per-layer KV entries and column metadata.
"""One fitted context containing column statistics and native Lattice KV pairs."""

from collections.abc import Mapping
from enum import Enum
from itertools import count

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
                return t.pin_memory() if i in pinned and t.is_cpu and not t.is_pinned() else t

            self._items = self._apply_tensor(restore)._items

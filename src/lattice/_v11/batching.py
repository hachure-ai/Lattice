"""Bound activation memory without changing member order or sampling rows."""

import gc

import numpy as np
import torch

from .._model.kv_cache import KVCacheEntry
from .._sklearn.adaptive_batching import estimate_memory
from .._sklearn.cache_residency import available_bytes
from .._sklearn.regression_inference import quantile_outputs
from .cache import Cache

MAX_ROWS = 49152
MAX_CELLS = 8388608
MEM_LIMIT = 38 * 1024**3


def memory(model, cols):
    # Tiny projects the four readout tokens to a narrower ICL representation.
    small = model.model_size == "small"
    work, kv, fixed = estimate_memory(
        columns=cols,
        groups=(cols + 2) // 3 + 4,
        cell=128,
        icl=512 if small else 256,
        layers=12,
        blocks=4 if small else 2,
        inducing=128,
        quantiles=0 if model._classification else 999,
        element_bytes=2,
    )
    return (work * 3 + 1) // 2, kv, fixed


def build_batch(owner, rows, cols):
    members = int(owner.n_estimators_)
    work, kv, fixed = memory(owner, cols)
    if owner.device_.type == "cpu":
        return 1
    free = available_bytes(owner.device_, limit=MEM_LIMIT)
    # Account for the parts of the ensemble already retained when the last slice is computed.
    budget = min(free // 2, free - members * (rows * kv + fixed))
    limit = min(
        members,
        MAX_ROWS // rows,
        MAX_CELLS // (rows * cols),
        budget // (rows * (work + 2 * kv) + 2 * fixed),
    )
    return 1 << (max(1, limit).bit_length() - 1)


def query_chunk(owner, rows, cols, *, reserve=0):
    members = owner.n_estimators_
    if owner.device_.type == "cpu":
        return max(1, min(rows, MAX_ROWS // members, MAX_CELLS // (members * cols)))
    work, _, _ = memory(owner, cols)
    # Discount storage that a host-backed request has yet to stage.
    free = available_bytes(owner.device_, limit=MEM_LIMIT) - reserve
    return max(
        1,
        min(
            rows,
            MAX_ROWS // members,
            MAX_CELLS // (members * cols),
            2_000_000 // cols,
            free // (2 * members * work),
        ),
    )


def stage_host_cache(owner, rows):
    """Keep the usual query shape and overlap the first transfer with encoding."""
    cache = owner.cache_
    device = next(owner.model_.parameters()).device
    size = cache.size()
    free = available_bytes(device, limit=MEM_LIMIT)
    cols = owner.ensemble_.indices.shape[1]
    # Plan as if the full cache were already resident, as in the default path.
    # If it cannot fit at all, leave room for column state and two ICL layers.
    reserve = size if size < free else cache.streaming_bytes()
    chunk = query_chunk(owner, rows, cols, reserve=reserve)
    if chunk < rows and size <= free // 2:
        try:
            return cache.prefetch(device, reuse=True), chunk
        except torch.cuda.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
    return cache.prefetch(device, reuse=False), chunk


def join(caches, batch, members):
    if batch == members:
        return caches[0].freeze()
    assert len(caches) * batch == members
    combined = Cache()

    # Release each source layer after copying. Never hold a second whole KV at peak.
    def stack(parts):
        assert all(t.shape[0] == batch for t in parts)
        return torch.cat(parts, 0)

    for key in list(caches[0]):
        parts = [c._items.pop(key) for c in caches]
        if isinstance(parts[0], KVCacheEntry):
            value = KVCacheEntry.concat(parts)
        else:
            value = stack(parts)
        combined._record(key, value)
        del parts, value
    assert all(not c for c in caches)
    return combined.freeze()


def _build(owner, x, y, batch):
    collected = []
    host = None
    offload = owner.device_.type == "cuda" and owner.kv_cache_device == "cpu"
    with owner._autocast():
        for i in range(0, owner.n_estimators_, batch):
            s = slice(i, i + batch)
            c = Cache()
            owner.model_(x[s], y[s], owner.ensemble_.mask[s], cache=c)
            if offload:
                if host is None:
                    host = c.allocate_host(owner.n_estimators_)
                host.copy_batch(i, c)
                del c
            else:
                collected.append(c)
    if host is not None:
        torch.cuda.current_stream(owner.device_).synchronize()
        return host.freeze()
    return join(collected, batch, owner.n_estimators_)


def build(owner, x, y):
    assert x.shape[0] == y.shape[0] == owner.n_estimators_
    width = x.shape[-1]
    batch = build_batch(owner, x.shape[1], width)
    while True:
        try:
            combined = _build(owner, x, y, batch)
            break
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch //= 2
        gc.collect()
        torch.cuda.empty_cache()
    return combined


def predict(owner, encoded, *, return_logits=False, cache=None, chunk=None, keys=None, alphas=None):
    # Without KV, each query chunk would repeat all training-row computations.
    if chunk is None:
        chunk = len(encoded)
        if owner.cache_ is not None:
            chunk = query_chunk(owner, len(encoded), owner.ensemble_.indices.shape[1])
    output = []
    i = 0
    while i < len(encoded):
        try:
            block = encoded[i : i + chunk]
            out = owner._chunk(block, return_logits=return_logits, cache=cache)
            if keys is not None:
                # Reduce each grid before retaining the next chunk on the device.
                out = quantile_outputs(owner.model_, out, keys, alphas)
        except torch.cuda.OutOfMemoryError:
            out = None
            if chunk == 1:
                raise
            chunk //= 2
        else:
            output.append(out)
            i += len(block)
            continue
        gc.collect()
        torch.cuda.empty_cache()
    if keys is not None:
        results = output[0] if len(output) == 1 else {
            key: np.concatenate([part[key] for part in output]) for key in keys
        }
        return results[keys[0]] if len(keys) == 1 else results
    return torch.cat(output).cpu().numpy()

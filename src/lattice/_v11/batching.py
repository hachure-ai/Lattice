"""Bound activation memory without changing member order or sampling rows."""

import gc

import torch

from .._model.kv_cache import KVCacheEntry
from .._sklearn.adaptive_batching import estimate_memory
from .._sklearn.cache_residency import available_bytes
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
    members = int(owner.n_estimators)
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


def query_chunk(owner, rows, cols):
    members = owner.n_estimators
    if owner.device_.type == "cpu":
        return max(1, min(rows, MAX_ROWS // members, MAX_CELLS // (members * cols)))
    work, _, _ = memory(owner, cols)
    # Already-resident KV has already been subtracted. Prefer splitting independent query rows.
    return max(
        1,
        min(
            rows,
            MAX_ROWS // members,
            MAX_CELLS // (members * cols),
            2_000_000 // cols,
            available_bytes(owner.device_, limit=MEM_LIMIT) // (2 * members * work),
        ),
    )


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
    with owner._autocast():
        for i in range(0, owner.n_estimators, batch):
            s = slice(i, i + batch)
            c = Cache()
            owner.model_(x[s], y[s], owner.ensemble_.mask[s], cache=c)
            collected.append(c)
    return join(collected, batch, owner.n_estimators)


def build(owner, x, y):
    assert x.shape[0] == y.shape[0] == owner.n_estimators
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


def predict(owner, encoded, *, return_logits=False):
    # Without KV, each query chunk would repeat all training-row computations.
    chunk = (
        len(encoded)
        if owner.cache_ is None
        else query_chunk(owner, len(encoded), owner.ensemble_.indices.shape[1])
    )
    output = []
    i = 0
    while i < len(encoded):
        try:
            out = owner._chunk(encoded[i : i + chunk], return_logits=return_logits)
        except torch.cuda.OutOfMemoryError:
            if chunk == 1:
                raise
            chunk //= 2
        else:
            output.append(out)
            i += len(out)
            continue
        gc.collect()
        torch.cuda.empty_cache()
    return torch.cat(output).cpu().numpy()

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for Lattice's shared SDPA, fixed-head checkpoints and inference cache.
"""Attention for model rows, inducing points and ICL context."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..._model.attention import sdpa_with_flattened_batch
from ..._model.kv_cache import KVCacheEntry
from .._kernels.rms_norm_cast import _triton_rms_norm_cast
from .._memory import chunk_memory_limit
from .rms_norm import RMSNorm
from .rope import RotaryEmbedding
from .scaling import LogScale


def _project_heads(x, transform, *, scaling=None, length=None, packed=False, record=False):
    """Use only on fresh linear outputs. Preserve the gated row transform."""
    if (
        _triton_rms_norm_cast is None
        or not x.is_cuda
        or not x.numel()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not torch.is_autocast_enabled("cuda")
        or x.dtype != torch.get_autocast_dtype("cuda")
        or x.dtype not in (torch.float16, torch.bfloat16)
        or x.size(-1) not in (32, 64)
    ):
        return None
    if packed:
        if x.ndim < 3 or x.stride()[-3:] != (2 * x.size(-2) * x.size(-1), x.size(-1), 1):
            return None
    elif type(scaling) is not LogScale or type(length) is not int:
        return None
    # The checkpoint wrapper is defined in block.py, which imports this module.
    from ..block import _RoPERMSNorm

    if type(transform) is _RoPERMSNorm and len(transform) == 2:
        rotary = transform[0]
        if type(rotary) is not RotaryEmbedding or rotary.inv_freq.shape != (x.size(-1) // 2,):
            return None
    elif type(transform) is nn.Sequential and len(transform) == 1:
        rotary = None
    else:
        return None
    norm = transform[-1]
    if (
        type(norm) is not RMSNorm
        or norm.weight is not None
        or norm.eps != 1e-6
        or norm.normalized_shape != x.shape[-1:]
    ):
        return None
    if scaling is not None and (
        scaling.head_scale.shape != (x.size(-2),)
        or not scaling.head_scale.is_contiguous()
        or scaling.head_scale.device != x.device
    ):
        return None
    for module in (transform, norm, rotary, scaling):
        if module is not None and (module._forward_pre_hooks or module._forward_hooks):
            return None
    return _triton_rms_norm_cast(
        x, None, norm.eps, None if rotary is None else rotary.tables(x), x.dtype,
        gain=None if packed else scaling.head_scale,
        key_length=1.0 if packed else float(max(1, length)),
        packed_heads=x.size(-2) if packed else 0,
        inplace=packed and not record,
    )


class SDPA(nn.Module):
    """Bridge the checkpoint's sequence-major projections to Lattice attention."""

    def forward(self, q, k, v, lengths=None, mask=None):
        if not q.numel():
            return q
        if lengths is not None and mask is not None:
            raise ValueError("Provide either lengths or an attention mask")
        batch = torch.broadcast_shapes(q.shape[:-3], k.shape[:-3], v.shape[:-3])
        if lengths is not None:
            batch = torch.broadcast_shapes(batch, lengths.shape)
            valid = torch.arange(k.size(-3), device=k.device) < lengths[..., None]
            mask = valid[..., None, None, :].expand(*batch, 1, q.size(-3), -1)
        elif mask is not None:
            batch = torch.broadcast_shapes(batch, mask.shape[:-3])
            mask = mask.expand(*batch, *mask.shape[-3:])
        if not k.size(-3) or 0 in batch:
            return q.new_zeros(*batch, *q.shape[-3:])
        if k.size(-3) == 1 and lengths is None and not torch.is_grad_enabled():
            if mask is None or mask.dtype == torch.bool:
                value = v.expand(*batch, *q.shape[-3:])
                return value if mask is None else value.masked_fill(~mask.transpose(-3, -2), 0)

        def heads(x):
            return x.expand(*batch, *x.shape[-3:]).transpose(-3, -2)

        result = sdpa_with_flattened_batch(
            heads(q), heads(k), heads(v), attn_mask=mask, allow_flash_attn3=False
        )
        return result.transpose(-3, -2)


class Attention(nn.Module):
    """A single QKV weight matrix serves both fresh and cached queries."""

    def __init__(
        self,
        channels,
        num_query_heads,
        query_transform,
        key_transform,
        query_scaling,
        gate,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if channels % num_query_heads:
            raise ValueError("The number of heads must divide the model width")
        self.num_query_heads = num_query_heads
        self.head_dim = channels // num_query_heads
        self.q_dim = channels
        self.qkv_lin = nn.Linear(channels, 3 * channels, device=device, dtype=dtype)
        self.query_transform = query_transform
        self.key_transform = key_transform
        self.query_scaling = query_scaling
        self.sdpa = SDPA()
        self.gate = gate
        self.out_lin = nn.Linear(channels, channels, device=device, dtype=dtype)

    def forward(self, query, context, lengths, mask, record):
        gate = None if self.gate is None else self.gate(query)
        proj = self.qkv_lin
        width = self.q_dim
        heads = (self.num_query_heads, self.head_dim)
        q = F.linear(query, proj.weight[:width], proj.bias[:width]).unflatten(-1, heads)
        if isinstance(context, KVCacheEntry):
            entry = context
            if entry.key.dtype != q.dtype or entry.value.dtype != q.dtype:
                raise ValueError("Cached projections and queries must use the same dtype")
        else:
            kv = F.linear(context, proj.weight[width:], proj.bias[width:])
            k, v = (x.unflatten(-1, heads) for x in kv.chunk(2, -1))
            # A recorded K gets its own compact allocation. Only transient K
            # shares storage with V, and we never overwrite an existing cache.
            key = None
            if kv.is_contiguous():
                key = _project_heads(k, self.key_transform, packed=True, record=record)
            k = self.key_transform(k) if key is None else key
            if record:
                # A strided V view would keep the entire pre-normalization KV projection alive.
                k = k.to(v.dtype).contiguous()
                v = v.contiguous()
            del kv
            entry = KVCacheEntry(k, v)
        if self.query_scaling is None:
            q = self.query_transform(q)
        else:
            if lengths is not None:
                length = lengths.unsqueeze(-1)
            elif mask is not None and mask.size(-1) > 1:
                length = mask.sum(-1).squeeze(-2)
            else:
                length = entry.key.size(-3)
            scaled = _project_heads(q, self.query_transform, scaling=self.query_scaling, length=length)
            q = (
                self.query_scaling(self.query_transform(q), key_len=length)
                if scaled is None else scaled
            )
        mixed = self.sdpa(q, entry.key, entry.value, lengths, mask).flatten(-2)
        out = self.out_lin(mixed if gate is None else mixed * gate)
        return (out, entry) if record else out


def _batch_indices(shape, start, stop, device):
    """Index a slice of flattened batches without copying a transposed row buffer."""
    if len(shape) == 1:
        return slice(start, stop)
    flat = torch.arange(start, stop, device=device)
    indices = []
    for width in reversed(shape):
        indices.append(flat % width)
        flat = flat // width
    return tuple(reversed(indices))


class TransformerBlock(nn.Module):
    """Pre-norm attention and MLP with a bounded workspace for independent tables."""

    def __init__(
        self,
        channels,
        num_query_heads,
        mlp,
        query_norm,
        key_value_norm,
        query_transform,
        key_transform,
        query_scaling,
        gate,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.mlp = mlp
        self.query_norm = query_norm
        self.key_value_norm = key_value_norm
        self.attn = Attention(
            channels,
            num_query_heads,
            query_transform,
            key_transform,
            query_scaling,
            gate,
            device,
            dtype,
        )

    def _attention_output(
        self, query, key_value, *, seqused_key_value=None, attn_mask=None, return_key_value=False
    ):
        if key_value is None:
            key_value = query
        if isinstance(key_value, torch.Tensor):
            key_value = self.key_value_norm(key_value)
        return self.attn(
            self.query_norm(query), key_value, seqused_key_value, attn_mask, return_key_value
        )

    def _residual(self, query, data, lengths, mask, record, out):
        update = self._attention_output(
            query, data, seqused_key_value=lengths, attn_mask=mask, return_key_value=record
        )
        if record:
            update, entry = update
        state = torch.add(update, query, out=out)
        state = torch.add(state, self.mlp(state), out=out)
        return (state, entry) if record else state

    def forward(
        self,
        query,
        key_value=None,
        seqused_key_value=None,
        attn_mask=None,
        *,
        return_key_value=False,
        batch_size_limit=None,
        out=None,
    ):
        cached = isinstance(key_value, KVCacheEntry)
        if cached and return_key_value:
            raise ValueError("Cannot record an already cached projection")
        if out is not None and torch.is_grad_enabled():
            raise RuntimeError("An output buffer requires inference mode")
        if key_value is None:
            key_value = query
        context = key_value.key if cached else key_value
        prefix = context.shape[:-3] if cached else context.shape[:-2]
        shape = torch.broadcast_shapes(query.shape[:-2], prefix)
        count = math.prod(shape)
        limit = batch_size_limit
        if limit == "auto":
            if query.is_cuda:
                item = (
                    torch.get_autocast_dtype("cuda").itemsize
                    if torch.is_autocast_enabled("cuda")
                    else query.element_size()
                )
                peak = self.peak_bytes_per_example(
                    item, query.size(-2), context.size(-3 if cached else -2)
                )
                limit = max(1, chunk_memory_limit(query.device) // max(1, peak))
            else:
                limit = 65535
        if (
            not limit
            or count <= limit
            or not query.size(-2)
            or torch.is_grad_enabled()
            or (return_key_value and shape != prefix)
        ):
            return self._residual(
                query, key_value, seqused_key_value, attn_mask, return_key_value, out
            )

        # Every chunk keeps its entire context. Views can be strided or broadcast,
        # so flatten only the destination when it is already contiguous.
        destination = out
        entries = None
        for start in range(0, count, limit):
            stop = min(count, start + limit)
            idx = _batch_indices(shape, start, stop, query.device)

            def take(x, trailing=2):
                if x is None:
                    return None
                tail = x.shape[-trailing:] if trailing else ()
                return x.expand(*shape, *tail)[idx]

            data = (
                KVCacheEntry(take(key_value.key, 3), take(key_value.value, 3))
                if cached
                else take(key_value)
            )
            direct = destination is not None and (
                destination.is_contiguous() or destination.ndim <= 3
            )
            buffer = destination.view(count, *query.shape[-2:])[start:stop] if direct else None
            part = self._residual(
                take(query),
                data,
                take(seqused_key_value, 0),
                take(attn_mask, 3),
                return_key_value,
                buffer,
            )
            if return_key_value:
                part, saved = part
                if entries is None:
                    entries = KVCacheEntry(
                        saved.key.new_empty(*shape, *saved.key.shape[1:]),
                        saved.value.new_empty(*shape, *saved.value.shape[1:]),
                    )
                for target, block in ((entries.key, saved.key), (entries.value, saved.value)):
                    target.view(count, *block.shape[1:])[start:stop].copy_(block)
                del saved, target, block
            if not direct:
                if destination is None:
                    destination = part.new_empty(*shape, *part.shape[-2:])
                destination[idx] = part.to(destination.dtype)
            del part, data
        return (destination, entries) if return_key_value else destination

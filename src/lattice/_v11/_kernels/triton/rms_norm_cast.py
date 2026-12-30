# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _load_input(
    x_ptr,
    cos_ptr,
    sin_ptr,
    row,
    offsets,
    c,
    mask,
    channels: tl.constexpr,
    seq_len,
    num_heads,
) -> tl.tensor:
    value = tl.load(x_ptr + offsets + c, mask=mask, other=0).to(tl.float32)
    if cos_ptr is not None:
        first = c < channels // 2
        partner = tl.where(first, c + channels // 2, c - channels // 2)
        other = tl.load(x_ptr + offsets + partner, mask=mask, other=0).to(tl.float32)
        table = (row // num_heads % seq_len)[:, None] * (channels // 2)
        table += c % (channels // 2)
        cos = tl.load(cos_ptr + table, mask=mask, other=0).to(tl.float32)
        sin = tl.load(sin_ptr + table, mask=mask, other=0).to(tl.float32)
        # Eager RoPE rounds both products and their sum in the input dtype.
        dtype = x_ptr.dtype.element_ty
        a = (value * cos).to(dtype).to(tl.float32)
        b = (other * sin).to(dtype).to(tl.float32)
        value = tl.where(first, a - b, a + b).to(dtype).to(tl.float32)
    return value


@triton.jit(do_not_specialize=["rows", "seq_len", "num_heads", "key_length"])
def _rms_norm_cast_kernel(
    x_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    gain_ptr,
    key_length,
    rows,
    seq_len,
    num_heads,
    channels: tl.constexpr,
    eps: tl.constexpr,
    block_rows: tl.constexpr,
    packed_heads: tl.constexpr,
    inplace: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows)
    offsets = row[:, None] * channels
    # The fresh projection interleaves H keys with H values per token.
    source = offsets
    if packed_heads:
        source = offsets + (row // packed_heads)[:, None] * (packed_heads * channels)
    mask = row[:, None] < rows
    groups = tl.arange(0, channels // 4)[None, :]
    total = tl.full((block_rows, channels // 4), 0, tl.float32)
    for i in tl.static_range(4):
        v = _load_input(  # ty: ignore[invalid-argument-type]
            x_ptr,
            cos_ptr,
            sin_ptr,
            row,
            source,
            groups * 4 + i,
            mask,
            channels,
            seq_len,
            num_heads,
        )
        total = tl.fma(v, v, total)
    if channels == 32:
        # Preserve CUDA's shuffle order when Triton packs adjacent groups.
        for shift in tl.static_range(2, -1, -1):
            indices = tl.broadcast_to(groups ^ (1 << shift), (block_rows, 8))
            total += tl.gather(total, indices, axis=1)
        total = tl.where(groups == 0, total, 0)
    variance = tl.sum(total, 1)  # ty: ignore[invalid-argument-type]
    c = tl.arange(0, channels)[None, :]
    value = _load_input(  # ty: ignore[invalid-argument-type]
        x_ptr,
        cos_ptr,
        sin_ptr,
        row,
        source,
        c,
        mask,
        channels,
        seq_len,
        num_heads,
    )
    value *= tl.rsqrt(variance[:, None] / channels + eps)
    if weight_ptr is not None:
        value *= tl.load(weight_ptr + c).to(tl.float32)
    if gain_ptr is not None:
        # Preserve both intermediate low-precision roundings in LogScale.
        dtype = out_ptr.dtype.element_ty
        gain = tl.load(gain_ptr + row % num_heads).to(dtype).to(tl.float32)
        # Match the original CUDA float32 log before rounding to the query dtype.
        log_length = tl.log(key_length).to(dtype).to(tl.float32)
        scaled = value.to(dtype).to(tl.float32) * log_length
        value = scaled.to(dtype).to(tl.float32) * gain[:, None]
    tl.store(out_ptr + (source if inplace else offsets) + c, value, mask=mask)


def rms_norm_cast(
    x: Tensor,
    weight: Tensor | None,
    eps: float,
    rope: tuple[Tensor, Tensor] | None,
    dtype: torch.dtype,
    *,
    gain: Tensor | None = None,
    key_length: float = 1.0,
    packed_heads: int = 0,
    inplace: bool = False,
) -> Tensor:
    if not packed_heads:
        x = x.contiguous()
    if weight is not None:
        weight = weight.contiguous()
    cos, sin = (None, None) if rope is None else (table.contiguous() for table in rope)
    channels = x.size(-1)
    rows = x.numel() // channels
    block_rows = 8
    grid = ((rows + block_rows - 1) // block_rows,)
    out = x if inplace else torch.empty_like(x, dtype=dtype, memory_format=torch.contiguous_format)
    with torch.cuda.device(x.device):
        cast(Any, _rms_norm_cast_kernel)[grid](
            x,
            weight,
            cos,
            sin,
            out,
            gain,
            key_length,
            rows,
            x.size(-3) if rope is not None else 1,
            x.size(-2) if rope is not None or gain is not None else 1,
            channels,
            eps,
            block_rows,
            packed_heads,
            inplace,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out

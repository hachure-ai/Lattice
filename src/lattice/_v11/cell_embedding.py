# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for Lattice's shared column grouping, ranks and Fourier features.
"""Typed Fourier projection for Lattice 1.1 checkpoints."""

import math

import torch
from torch import nn

from .._model.embedding import circular_groups, column_midranks, sorted_columns
from .._model_fourier_hybrid.embedding import fourier_features, typed_frequencies
from ._memory import chunk_memory_limit


class CellEmbedding(nn.Module):
    """Aggregate each group in one projection and preserve checkpoint key names."""

    def __init__(
        self,
        channels,
        group_size,
        num_frequencies,
        device=None,
        dtype=None,
        *,
        include_raw_value=False,
        include_ecdf=False,
        layernorm=False,
    ):
        super().__init__()
        self.channels = channels
        self.group_size = group_size
        self.num_frequencies = num_frequencies
        self.include_raw_value = include_raw_value
        factory = dict(device=device, dtype=dtype)
        width = 2 * num_frequencies + int(include_raw_value)
        self.num_freq = nn.Parameter(torch.randn(group_size, num_frequencies, **factory))
        self.cat_freq = nn.Parameter(torch.randn(group_size, num_frequencies, **factory))
        self.num_lin = nn.Linear(width, channels, **factory)
        self.cat_lin = nn.Linear(width, channels, **factory)
        self.nan_lin = nn.Linear(group_size, channels, bias=False, **factory)
        self.ecdf_lin = None
        if include_ecdf:
            self.register_buffer(
                "ecdf_harmonics", torch.arange(1, 5, device=device), persistent=False
            )
            self.ecdf_lin = nn.Linear(group_size * 8, channels, bias=False, **factory)
        self.output_norm = nn.LayerNorm(channels, **factory) if layernorm else None

    @staticmethod
    def _impute(x, train_size, cache):
        if cache is not None and cache.is_replaying:
            mean = cache["cell_impute_mean"]
        else:
            if isinstance(train_size, torch.Tensor):
                rows = torch.arange(x.size(-2), device=x.device)
                valid = rows < train_size[..., None]
                support = x.masked_fill(~valid[..., None], torch.nan)
            else:
                support = x[..., :train_size, :]
            mean = support.nanmean(dim=-2, keepdim=True)
            mean = mean.masked_fill(mean.isnan(), 0.0)
            if cache is not None and cache.is_recording:
                cache._record("cell_impute_mean", mean)
        missing = x.isnan()
        return torch.where(missing, mean, x), missing

    @staticmethod
    def _ecdf_rank(x, train_size, context_row_limit, cache):
        if cache is not None and cache.is_replaying:
            reference = cache["cell_ecdf_reference"]
            counts = cache["cell_ecdf_counts"]
        else:
            if isinstance(train_size, torch.Tensor):
                support = x[..., :context_row_limit, :]
                rows = torch.arange(support.size(-2), device=x.device)
                support = support.masked_fill((rows >= train_size[..., None])[..., None], torch.inf)
                counts = train_size[..., None, None].long()
            else:
                support = x[..., :train_size, :]
                counts = x.new_full((*x.shape[:-2], 1, 1), support.size(-2), dtype=torch.long)
            reference = sorted_columns(support.float())
            if cache is not None and cache.is_recording:
                cache._record("cell_ecdf_reference", reference)
                cache._record("cell_ecdf_counts", counts)
        if not reference.size(-1):
            return x.new_full(x.shape, 0.5, dtype=torch.float32)
        # Clamp inputs before ranking and divide by tensor counts, as in the checkpoint.
        last = (counts - 1).clamp_min(0).expand(*reference.shape[:-1], 1)
        values = x.transpose(-2, -1).float().clamp(reference[..., :1], reference.gather(-1, last))
        return column_midranks(reference, values.contiguous(), counts).transpose(-2, -1)

    def _group(self, x, mask, missing, ranks, num_columns):
        # 1.1 starts each group at the current feature (0, 1, 3), not its successor.
        size = self.group_size
        width = x.size(-1)
        if num_columns is None:
            index = circular_groups(x, size, offset=-1).view(width, size)

            def take(t):
                return t[..., index]

            grouped_mask = mask[..., None, index]
        else:
            offsets = x.new_tensor([2**i - 1 for i in range(size)], dtype=torch.long)
            col = torch.arange(width, device=x.device)[:, None] + offsets
            index = (col % num_columns[..., None, None]).flatten(-2)
            rows = index.unsqueeze(-2).expand(*x.shape[:-1], -1)

            def take(t):
                return t.gather(-1, rows).unflatten(-1, (width, size))

            grouped_mask = mask.expand(*x.shape[:-2], width).gather(-1, index)
            grouped_mask = grouped_mask.unflatten(-1, (width, size)).unsqueeze(-3)
        return take(x), grouped_mask, take(missing), None if ranks is None else take(ranks)

    def _projection(self, mask, dtype):
        freq = typed_frequencies(mask, self.num_freq.float(), self.cat_freq.float())
        weights = torch.where(
            mask[..., None, None], self.cat_lin.weight.to(dtype), self.num_lin.weight.to(dtype)
        )
        bias = torch.where(mask[..., None], self.cat_lin.bias, self.num_lin.bias)
        # Combine slots before matmul. Separately projecting and summing rounds differently.
        weights = weights.transpose(-3, -2).flatten(-2).squeeze(-4).mT
        return freq.transpose(-4, -3), weights, bias.sum(-2).to(dtype)

    def _embed(self, x, missing, ranks, projection, out):
        freq, weights, bias = projection
        values = x.transpose(-3, -2)
        packed = values.new_empty((*values.shape, self.num_lin.in_features), dtype=weights.dtype)
        start = int(self.include_raw_value)
        if start:
            packed[..., 0] = values
        fourier_features(values, freq, out=packed[..., start:])
        if out is None or out.dtype != weights.dtype or torch.compiler.is_compiling():
            result = torch.matmul(packed.flatten(-2), weights).transpose(-3, -2)
            if out is not None:
                result = out.copy_(result)
        else:
            torch.matmul(packed.flatten(-2), weights, out=out.transpose(-3, -2))
            result = out
        del packed
        result += bias.to(result.dtype)
        indicator = self.nan_lin(missing.to(result.dtype))
        if self.output_norm is None:
            result += indicator
        if self.ecdf_lin is not None:
            harmonics = self.ecdf_harmonics.float() * math.pi
            features = fourier_features(ranks, harmonics).flatten(-2)
            result += self.ecdf_lin(features.to(self.ecdf_lin.weight.dtype)).to(result.dtype)
        if self.output_norm is not None:
            normalized = self.output_norm(result).to(result.dtype)
            normalized += indicator
            if out is None:
                return normalized
            out.copy_(normalized)
        return result

    def forward(
        self,
        x,
        categorical_mask,
        *,
        train_size=None,
        context_row_limit=None,
        num_columns=None,
        cache=None,
        batch_size_limit=None,
        out=None,
    ):
        if out is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("'out' requires gradients to be disabled")
            if out.shape != (*x.shape, self.channels):
                raise ValueError("'out' has an incorrect shape")
        if train_size is None and not (cache is not None and cache.is_replaying):
            raise ValueError("train_size is required without a fitted cache")
        x, missing = self._impute(x, train_size, cache)
        ranks = (
            None
            if self.ecdf_lin is None
            else self._ecdf_rank(x, train_size, context_row_limit, cache)
        )
        x, mask, missing, ranks = self._group(x, categorical_mask, missing, ranks, num_columns)
        amp = torch.is_autocast_enabled(x.device.type)
        dtype = torch.get_autocast_dtype(x.device.type) if amp else x.dtype
        projection = self._projection(
            mask, dtype if amp and not torch.is_grad_enabled() else self.num_lin.weight.dtype
        )
        if batch_size_limit == "auto":
            batch_size_limit = None
            if (
                x.is_cuda
                and not torch.compiler.is_dynamo_compiling()
                and not torch.is_grad_enabled()
            ):
                fixed = sum(t.numel() * t.element_size() for t in projection)
                elements = self.group_size * self.num_lin.in_features + 2 * self.channels
                budget = chunk_memory_limit(x.device) - fixed
                batch_size_limit = max(1, budget // (elements * dtype.itemsize))
        if batch_size_limit is None or torch.is_grad_enabled():
            return self._embed(x, missing, ranks, projection, out)
        if out is None:
            out = x.new_empty((*x.shape[:-1], self.channels), dtype=dtype)
        per_row = math.prod(x.shape[:-3]) * x.size(-2)
        step = max(1, batch_size_limit // max(1, per_row))
        for start in range(0, x.size(-3), step):
            part = (..., slice(start, start + step), slice(None), slice(None))
            self._embed(
                x[part],
                missing[part],
                None if ranks is None else ranks[part],
                projection,
                out[part],
            )
        return out

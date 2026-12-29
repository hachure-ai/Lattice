# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.

"""Column attention with a reusable bank of learned inducing points."""

import torch
from ..._model.kv_cache import KVCacheEntry


class InducedTransformerBlock(torch.nn.Module):
    def __init__(
        self, channels, num_inducing_points, inducing_block, output_block, device=None, dtype=None
    ):
        super().__init__()
        self.inducing_block = inducing_block
        self.output_block = output_block
        self.inducing_points = torch.nn.Parameter(
            torch.empty(num_inducing_points, channels, device=device, dtype=dtype)
        )
        torch.nn.init.trunc_normal_(self.inducing_points, std=0.02)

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
        # Cached inference skips the context-to-inducing-point pass.
        if not isinstance(key_value, KVCacheEntry):
            key_value = self.inducing_block(
                self.inducing_points,
                query if key_value is None else key_value,
                seqused_key_value=seqused_key_value,
                attn_mask=None if attn_mask is None else attn_mask[..., None, None, :],
                batch_size_limit=batch_size_limit,
            )
        return self.output_block(
            query,
            key_value,
            return_key_value=return_key_value,
            batch_size_limit=batch_size_limit,
            out=out,
        )

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.


from typing import Any

import torch
from torch import Tensor
from torch.nn import Linear, Sequential, Sigmoid

from .._model.kv_cache import KVCacheEntry
from lattice._v11.nn import (
    LogScale,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    TransformerBlock,
)


class _RoPERMSNorm(Sequential):
    def forward(self, input: Tensor) -> Tensor:
        rope, norm = self
        return norm(input, rope=rope)


class LatticeBlock(TransformerBlock):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        query_scaling: LogScale | None,
        rope: RotaryEmbedding | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        output_gate: bool = False,
    ) -> None:
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        def head_norm():
            norm = RMSNorm(
                channels // num_heads, eps=1e-6, elementwise_affine=False, **factory_kwargs
            )
            return Sequential(norm) if rope is None else _RoPERMSNorm(rope, norm)

        mlp_norm = RMSNorm(channels, **factory_kwargs)
        hidden = 2 * channels
        mlp = Sequential(mlp_norm, SwiGLU(channels, hidden, **factory_kwargs))
        super().__init__(
            channels=channels,
            num_query_heads=num_heads,
            mlp=mlp,
            query_norm=RMSNorm(channels, **factory_kwargs),
            key_value_norm=RMSNorm(channels, **factory_kwargs),
            query_transform=head_norm(),
            key_transform=head_norm(),
            query_scaling=query_scaling,
            gate=(
                Sequential(Linear(channels, channels, **factory_kwargs), Sigmoid())
                if output_gate
                else None
            ),
            **factory_kwargs,
        )
        self.swiglu_hidden_channels = hidden

    def attention_only(
        self,
        query: Tensor,
        key_value: Tensor | KVCacheEntry,
        *,
        seqused_key_value: Tensor | None = None,
        return_key_value: bool = False,
    ) -> Tensor | tuple[Tensor, KVCacheEntry]:
        """Compute the attention update used by block attention residuals."""
        return self._attention_output(
            query=query,
            key_value=key_value,
            seqused_key_value=seqused_key_value,
            return_key_value=return_key_value,
        )

    def peak_bytes_per_example(
        self,
        element_size: int,
        query_length: int,
        key_value_length: int | None = None,
    ) -> int:
        r""":meta private:"""
        length = max(query_length, key_value_length or 0)
        elements = 8 * length * self.attn.q_dim
        if self.attn.gate is not None:
            elements += 2 * query_length * self.attn.q_dim
        elements += 2 * query_length * self.swiglu_hidden_channels
        return elements * element_size

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.


from typing import Any

import torch
from torch import Tensor
from torch.nn import (
    GELU,
    Embedding,
    Linear,
    ModuleList,
    Sequential,
)

from lattice._v11.attention_residual import BlockAttentionResidual
from lattice._v11.block import LatticeBlock
from .cache import Cache
from .many_class import embed_targets
from lattice._v11.nn import LogScale, RMSNorm


class ICLBlock(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        out_channels: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        output_gate: bool = False,
        attn_res_block_size: int | None = None,
    ) -> None:
        super().__init__()
        if attn_res_block_size is not None and attn_res_block_size < 1:
            raise ValueError("AttnRes block size must be positive")
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.attn_res_block_size = attn_res_block_size

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, bias=False, **factory_kwargs)

        self.layers = ModuleList(
            LatticeBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=LogScale(
                    num_heads=num_heads,
                    **factory_kwargs,
                ),
                output_gate=output_gate,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )

        self.norm = RMSNorm(channels, **factory_kwargs)
        self.head = Sequential(
            Linear(channels, 2 * channels, **factory_kwargs),
            GELU(),
            Linear(2 * channels, out_channels, **factory_kwargs),
        )
        if attn_res_block_size is not None:
            self.attn_res_attention = ModuleList(
                BlockAttentionResidual(channels, **factory_kwargs) for _ in range(num_layers - 1)
            )
            self.attn_res_ffn = ModuleList(
                BlockAttentionResidual(channels, **factory_kwargs) for _ in range(num_layers)
            )
            self.attn_res_output = BlockAttentionResidual(channels, **factory_kwargs)

    def forward(
        self,
        x: Tensor,  # [..., R, D]
        y: Tensor,  # [..., R_train]
        *,
        cache: Cache | None = None,
        train_size: Tensor | None = None,
    ) -> Tensor:  # [..., R or R_test, out_channels]
        R_train = y.size(-1)
        if y.numel():
            labels = embed_targets(self, y, train_size)
            x[..., :R_train, :] += labels.to(x.dtype)
            del labels

        combine = select_mixer(self, x, train_size)
        block_size = self.attn_res_block_size
        completed: tuple[Tensor, ...] = ()
        partial = x if block_size is not None else None
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, LatticeBlock)
            last_layer = i == len(self.layers) - 1
            if block_size is not None:
                assert partial is not None
                if i > 0:
                    x = combine(self.attn_res_attention[i - 1], completed, partial)
                if i % block_size == 0:
                    completed = (*completed, partial)
                    partial = None

            x = self._apply_layer(
                layer,
                x,
                R_train,
                cache=cache,
                cache_key=f"icl_block.layer{i}",
                train_size=train_size,
                last_layer=last_layer,
            )
            if block_size is not None:
                # The fixed-split final layer only computes query outputs.
                if last_layer and train_size is None:
                    completed = tuple(source[..., R_train:, :] for source in completed)
                    if partial is not None:
                        partial = partial[..., R_train:, :]
                partial = x if partial is None else partial + x
                assert layer.mlp is not None
                partial = partial + layer.mlp(combine(self.attn_res_ffn[i], completed, partial))

        if block_size is not None:
            assert partial is not None
            x = combine(self.attn_res_output, completed, partial)
        return self.head(self.norm(x))

    def _apply_layer(
        self,
        layer: LatticeBlock,
        x: Tensor,
        num_context_rows: int,
        *,
        cache: Cache | None,
        cache_key: str,
        train_size: Tensor | None,
        last_layer: bool,
    ) -> Tensor:
        # The last layer only needs to materialize query outputs. Its keys
        # and values still cover every context row, including during fit.
        context = x[..., :num_context_rows, :]
        query = x[..., num_context_rows:, :] if last_layer and train_size is None else x
        if cache is not None and cache.is_replaying:
            context = cache[cache_key]
        recording = cache is not None and cache.is_recording
        update = layer.attention_only if self.attn_res_block_size is not None else layer
        result = update(
            query=query, key_value=context, seqused_key_value=train_size, return_key_value=recording
        )
        if recording:
            result, entry = result
            cache._record(cache_key, entry)
        return result


def _native(mod, completed, partial):
    return mod(completed, partial)


def select_mixer(block, x, train_size):
    if (
        not x.is_cuda
        or torch.is_grad_enabled()
        or block.training
        or train_size is not None
        or x.ndim != 3
        or x.size(-1) not in (256, 512)
        or block.attn_res_block_size != 2
        or len(block.layers) != 12
        or x.size(0) * x.size(1) < 16
        or x.numel() * 7 >= 2**31
    ):
        return _native
    try:
        from .fused import Mixer
    except ImportError:
        return _native
    return Mixer(x)

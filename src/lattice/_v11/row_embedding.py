# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.


from typing import Any

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, ModuleList, Parameter

from .block import LatticeBlock
from .cache import Cache
from .cell_embedding import CellEmbedding
from .staged import needs_staging, staged_forward
from .many_class import embed_targets
from .nn import (
    GatedLogScale,
    InducedTransformerBlock,
    LogScale,
    RMSNorm,
    RotaryEmbedding,
)


class RowEmbedding(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: int,
        num_layers: int,
        num_heads: int,
        group_size: int,
        num_frequencies: int,
        num_inducing_points: int,
        num_readout_tokens: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        *,
        cell_raw_value: bool = False,
        cell_ecdf: bool = False,
        cell_layernorm: bool = False,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.channels = channels

        self.cell_embedding = CellEmbedding(
            channels=channels,
            group_size=group_size,
            num_frequencies=num_frequencies,
            include_raw_value=cell_raw_value,
            include_ecdf=cell_ecdf,
            layernorm=cell_layernorm,
            **factory_kwargs,
        )

        self.y_emb: torch.nn.Module | None = None
        self.y_lin: torch.nn.Module | None = None
        if num_classes > 0:
            self.y_emb = Embedding(num_classes, channels, **factory_kwargs)
        else:
            self.y_lin = Linear(1, channels, bias=False, **factory_kwargs)

        self.readout_token = Parameter(torch.empty(num_readout_tokens, channels, **factory_kwargs))
        torch.nn.init.trunc_normal_(self.readout_token, std=0.02)

        rope = RotaryEmbedding(channels // num_heads, **factory_kwargs)

        self.col_blocks = ModuleList(
            InducedTransformerBlock(
                channels=channels,
                num_inducing_points=num_inducing_points,
                inducing_block=LatticeBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=LogScale(
                        num_heads=num_heads,
                        **factory_kwargs,
                    ),
                    **factory_kwargs,
                ),
                output_block=LatticeBlock(
                    channels=channels,
                    num_heads=num_heads,
                    query_scaling=None,
                    **factory_kwargs,
                ),
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.row_blocks = ModuleList(
            LatticeBlock(
                channels=channels,
                num_heads=num_heads,
                query_scaling=GatedLogScale(
                    channels=channels // num_heads,
                    num_heads=num_heads,
                    hidden_channels=64,
                    **factory_kwargs,
                ),
                rope=rope,
                **factory_kwargs,
            )
            for _ in range(num_layers)
        )
        self.norm = RMSNorm(channels, **factory_kwargs)

    def forward(
        self,
        x,
        y,
        categorical_mask,
        *,
        cache: Cache | None = None,
        num_columns=None,
        many_classes=None,
        train_size=None,
    ) -> Tensor:
        """Alternate column and row attention on a table with leading readout tokens."""
        *batch, rows, columns = x.shape
        context = y.size(-1)
        tokens = self.readout_token.size(0)
        lengths = None if num_columns is None else (num_columns + tokens).unsqueeze(-1).int()
        support = None if train_size is None else train_size.unsqueeze(-1)
        recording = cache is not None and cache.is_recording
        replay = cache is not None and cache.is_replaying
        inplace = not torch.is_grad_enabled() and train_size is None

        if (
            inplace
            and cache is None
            and self.y_emb is None
            and num_columns is None
            and batch == [1]
            and x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and needs_staging(rows, columns, tokens, self.channels)
        ):
            return staged_forward(self, x, y, categorical_mask)

        # A single allocation backs both views. During autograd keep each layer's inputs.
        if inplace:
            dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype
            )
            table = x.new_empty(*batch, rows, tokens + columns, self.channels, dtype=dtype)
            table[..., :tokens, :] = self.readout_token.to(dtype)
        cells = self.cell_embedding(
            x,
            categorical_mask,
            train_size=context if train_size is None else train_size,
            context_row_limit=context,
            num_columns=num_columns,
            cache=cache,
            batch_size_limit="auto" if inplace else None,
            out=table[..., tokens:, :] if inplace else None,
        )
        if y.numel():
            labels = embed_targets(self, y, train_size, many_classes)
            cells[..., :context, :, :] += labels.unsqueeze(-2).to(cells.dtype)
            del labels
        if not inplace:
            readout = self.readout_token.expand(*batch, rows, -1, -1)
            table = torch.cat((readout.to(cells.dtype), cells), dim=-2)
        del cells

        for i, (column, row) in enumerate(zip(self.col_blocks, self.row_blocks)):
            key = f"row_embedding.col_block{i}"
            features = table[..., tokens:, :].transpose(-2, -3)
            result = column(
                features,
                cache[key] if replay else features[..., :context, :],
                seqused_key_value=support,
                return_key_value=recording,
                batch_size_limit="auto",
                out=features if inplace else None,
            )
            if recording:
                result, entry = result
                cache._record(key, entry)
            if not inplace:
                table = torch.cat((table[..., :tokens, :], result.transpose(-2, -3)), dim=-2)
            del features, result

            # Only the four readouts feed the ICL stack.
            query = table[..., :tokens, :] if i + 1 == len(self.row_blocks) else table
            table = row(
                query,
                table,
                seqused_key_value=lengths,
                batch_size_limit="auto",
                out=query if inplace else None,
            )
            del query
        return self.norm(table).flatten(-2)

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.


from __future__ import annotations

from functools import cached_property

import torch
from torch import Tensor
from torch.nn import Identity, Linear

from .._model.quantile_dist import QuantileToDistribution
from .cache import Cache
from .icl import ICLBlock
from .many_class import NATIVE_CLASSES, hierarchical_logits
from .row_embedding import RowEmbedding


class Network(torch.nn.Module):
    """Architecture shared by cached and uncached Lattice 1.1 inference."""

    def __init__(self, *, classification: bool, size: str, device: torch.device):
        super().__init__()
        tiny = size == "tiny"
        width = 256 if tiny else 512
        classes = NATIVE_CLASSES if classification else 0
        self.row_embedding = RowEmbedding(
            num_classes=classes,
            channels=128,
            num_layers=2 if tiny else 4,
            num_heads=4,
            group_size=3,
            num_frequencies=32,
            num_inducing_points=128,
            num_readout_tokens=4,
            cell_raw_value=True,
            cell_ecdf=True,
            cell_layernorm=True,
            device=device,
        )
        self.row_project = Linear(512, width, device=device) if tiny else Identity()
        self.icl_block = ICLBlock(
            num_classes=classes,
            out_channels=classes or 999,
            channels=width,
            num_layers=12,
            num_heads=8,
            output_gate=True,
            attn_res_block_size=2,
            device=device,
        )

    @cached_property
    def quantile_dist(self):
        """Use the 1.0 probability grid, including for previously saved networks."""
        return QuantileToDistribution(num_quantiles=999)

    def forward(
        self,
        x: Tensor,  # [..., R, C]
        y: Tensor,  # [..., R_train]
        categorical_mask: Tensor,  # [..., C]
        *,
        cache: Cache | None = None,
        many_classes: int | None = None,
        row_labels: Tensor | None = None,
    ) -> Tensor:  # [..., R_test, num_classes or num_quantiles]
        x = self.row_embedding(
            x, y if row_labels is None else row_labels, categorical_mask, cache=cache,
            many_classes=many_classes if row_labels is None else None,
        )
        x = self.row_project(x)
        if many_classes is not None:
            return hierarchical_logits(self.icl_block, x, y, many_classes)
        return self.icl_block(x=x, y=y, cache=cache)

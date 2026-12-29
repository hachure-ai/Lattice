# Portions derived from TabICLv2:
# Copyright (c) 2025, Soda team @ Inria
# Licensed under the BSD 3-Clause License; see ../../_model/LICENSE.

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.

"""Temperature scaling for the ICL, column and row attention layers."""

import torch
from torch import nn


class LogScale(nn.Module):
    def __init__(self, num_heads, device=None, dtype=None):
        super().__init__()
        self.head_scale = nn.Parameter(torch.rand(num_heads, device=device, dtype=dtype))

    def forward(self, query, *, key_len):
        # Unlike 1.0 SSMax the checkpoint rounds after multiplying by log(n).
        length = (
            key_len.float()
            if torch.is_tensor(key_len)
            else query.new_full((), key_len, dtype=torch.float32)
        )
        log_n = length.clamp_min(1).log().to(query.dtype)
        return (query * log_n[..., None, None]) * self.head_scale.to(query.dtype)[:, None]


class GatedLogScale(LogScale):
    """Row attention also modulates the temperature per query channel."""

    def __init__(self, channels, num_heads, hidden_channels, device=None, dtype=None):
        super().__init__(num_heads, device=device, dtype=dtype)
        self.gate = nn.Sequential(
            nn.Linear(channels, hidden_channels, device=device, dtype=dtype),
            nn.GELU(),
            nn.Linear(hidden_channels, channels, device=device, dtype=dtype),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, query, *, key_len):
        scaled = super().forward(query, key_len=key_len)
        gate = self.gate(query.flatten(0, -2)).view_as(query)
        return scaled * (1 + gate.tanh())

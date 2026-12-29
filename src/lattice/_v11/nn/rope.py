# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.


import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """One fixed split-half rotation per position, shared by all row blocks."""

    def __init__(self, channels, device=None, dtype=None):
        super().__init__()
        index = torch.arange(0, channels, 2, device=device, dtype=dtype)
        self.inv_freq = nn.Parameter(1.0 / (100_000 ** (index / channels)), requires_grad=False)

    def tables(self, x):
        positions = torch.arange(x.size(-3), device=x.device, dtype=torch.float32)
        angles = positions[:, None] * self.inv_freq
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)

    def forward(self, x):
        cos, sin = self.tables(x)
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
        left, right = x.chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)

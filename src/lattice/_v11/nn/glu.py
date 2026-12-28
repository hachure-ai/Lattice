# Portions derived from TabFM:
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
# Modified for standalone Lattice 1.1 inference.


from torch import nn

from ..._model.layers import swiglu


class SwiGLU(nn.Module):
    """Keep the original state dict layout and run the Lattice feedforward layer."""

    def __init__(self, channels, hidden_channels, device=None, dtype=None):
        super().__init__()
        self.up_lin = nn.Linear(channels, hidden_channels, device=device, dtype=dtype)
        self.gate_lin = nn.Linear(channels, hidden_channels, device=device, dtype=dtype)
        self.down_lin = nn.Linear(hidden_channels, channels, device=device, dtype=dtype)

    def forward(self, x):
        return swiglu(x, self.gate_lin, self.up_lin, self.down_lin)

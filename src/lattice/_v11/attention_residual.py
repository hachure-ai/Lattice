# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.

import torch
from torch import Tensor
from torch.nn import Linear, Module, Parameter


class BlockAttentionResidual(Module):
    """Mix the input and depth blocks independently for each row."""

    def __init__(
        self,
        channels: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.key_gain = Parameter(torch.ones(channels, device=device, dtype=dtype))
        self.score = Linear(channels, 1, bias=False, device=device, dtype=dtype)
        torch.nn.init.zeros_(self.score.weight)

    def forward(self, completed: tuple[Tensor, ...], partial: Tensor) -> Tensor:
        """Apply softmax across the completed blocks and the partial block."""
        # Stacked sources have shape [..., rows, depth, channels].
        values = torch.stack((*completed, partial), dim=-2).float()
        inverse_rms = (values.square().mean(dim=-1) + 1e-6).rsqrt()
        score_weight = self.key_gain.float() * self.score.weight[0].float()
        logits = (values * score_weight).sum(dim=-1) * inverse_rms
        return (
            (values * logits.softmax(dim=-1).unsqueeze(-1))
            .sum(dim=-2)
            .to(partial.dtype)
        )

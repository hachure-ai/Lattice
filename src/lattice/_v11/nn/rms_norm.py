# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for standalone Lattice 1.1 inference.

import torch
from torch import Tensor

from lattice._v11._kernels.rms_norm_cast import rms_norm_cast
from lattice._v11.nn.rope import RotaryEmbedding


class RMSNorm(torch.nn.RMSNorm):
    """A :class:`torch.nn.RMSNorm` that dispatches to an efficient kernel."""

    def forward(
        self,
        x: Tensor,
        rope: RotaryEmbedding | None = None,
    ) -> Tensor:
        """Apply optional rotary embeddings before normalization.

        Args:
            x: Input with shape ``[..., C]``, or ``[..., S, H, C]`` with
                rotary embeddings, where ``S`` is the sequence length,
                ``H`` is the number of heads, and ``C`` is channels per head.
            rope: Optional rotary embedding applied to the input.
        """
        if (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and not torch.is_grad_enabled()
            and x.dtype in {torch.float16, torch.bfloat16, torch.float32}
            and x.shape[-1:] == self.normalized_shape
            and (
                self.weight is None
                or self.weight.dtype in {torch.float16, torch.bfloat16, torch.float32}
            )
        ):
            cos_sin: tuple[Tensor, Tensor] | None = None
            if rope is not None:
                if torch.compiler.is_compiling():
                    x = rope(x)
                else:
                    cos_sin = rope.tables(x)
            eps = self.eps if self.eps is not None else torch.finfo(torch.float32).eps
            return rms_norm_cast(x, self.weight, eps, rope=cos_sin)
        return super().forward(x if rope is None else rope(x))

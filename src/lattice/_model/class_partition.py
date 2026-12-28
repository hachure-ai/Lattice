# Adapted from TabICL v2 (https://github.com/soda-inria/tabicl).
# Copyright (c) 2025 Soda team @ Inria. BSD 3-Clause License; see NOTICE and
# src/lattice/_model/LICENSE.
"""Shared label partitioning for classification above a model's native limit."""

import math
from typing import List

from torch import Tensor


def mixed_radix_bases(num_classes: int, max_classes: int) -> List[int]:
    """Choose balanced bases whose product covers all labels."""
    if num_classes <= max_classes:
        return [num_classes]
    digits = math.ceil(math.log(num_classes) / math.log(max_classes))
    base = min(math.ceil(num_classes ** (1.0 / digits)), max_classes)
    bases = [base] * digits
    product = base**digits
    for i in range(digits):
        if product >= num_classes:
            break
        if bases[i] < max_classes:
            product = product // bases[i] * (bases[i] + 1)
            bases[i] += 1
    return bases


def mixed_radix_digit(y: Tensor, digit_idx: int, bases: List[int]) -> Tensor:
    """Extract a digit in most-significant-first order."""
    return (y.long() // math.prod(bases[digit_idx + 1 :])) % bases[digit_idx]


def group_bounds(num_classes: int, max_classes: int) -> List[int]:
    """Half-open intervals with one extra label in each of the first groups."""
    if num_classes <= max_classes:
        return [0, num_classes]
    groups = min(math.ceil(num_classes / max_classes), max_classes)
    size, extra = divmod(num_classes, groups)
    return [i * size + min(i, extra) for i in range(groups + 1)]

"""Evaluate predictions overall and on user-defined slices."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class SliceMetrics:
    """Sample counts, scores, and evaluation status for a set of rows."""

    n_samples: int
    weight_sum: float | None
    scores: dict[str, float]
    skipped: bool
    metric_errors: dict[str, str]


@dataclass(frozen=True)
class SliceReport:
    """Metrics across all rows and on each supplied slice."""

    overall: SliceMetrics
    by_slice: dict[str, SliceMetrics]


def evaluate_slices(
    y_true,
    y_pred,
    *,
    slices: Mapping[str, object],
    metrics: Mapping[str, Callable[..., float]],
    sample_weight=None,
    min_samples: int = 1,
    errors: Literal["raise", "record"] = "raise",
) -> SliceReport:
    """Score existing predictions across named, potentially overlapping slices.

    Rows are aligned by position. Each slice is a one-dimensional boolean mask
    over the supplied rows. Metrics accept ``(y_true, y_pred)`` and return a
    scalar. If ``sample_weight`` is supplied, metrics also receive those weights
    as a keyword argument. Vector predictions such as probability matrices
    retain their trailing dimensions in each slice.

    Slices with fewer than ``min_samples`` rows or zero total weight are marked
    skipped and have NaN scores. ``errors="record"`` also substitutes NaN for a
    metric that raises ``ValueError``, and stores its message in ``metric_errors``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim == 0 or y_pred.ndim == 0 or len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must have the same positive number of rows")
    if not isinstance(slices, Mapping) or not slices:
        raise ValueError("slices must map names to boolean masks")
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError("metrics must map names to scalar metric functions")
    if any(not isinstance(name, str) or not name for name in (*slices, *metrics)):
        raise ValueError("slice and metric names must be nonempty strings")
    if not all(callable(metric) for metric in metrics.values()):
        raise ValueError("each metric must be callable")
    if (
        not isinstance(min_samples, Integral)
        or isinstance(min_samples, (bool, np.bool_))
        or min_samples < 1
    ):
        raise ValueError("min_samples must be a positive integer")
    if errors not in ("raise", "record"):
        raise ValueError("errors must be 'raise' or 'record'")

    n_samples = len(y_true)
    weights = None
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=float)
        if weights.shape != (n_samples,) or not np.isfinite(weights).all():
            raise ValueError("sample_weight must provide one finite weight per row")
        if np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("sample_weight must be nonnegative with at least one positive weight")

    masks = {}
    for name, values in slices.items():
        mask = np.asarray(values)
        if mask.shape != (n_samples,) or mask.dtype.kind != "b":
            raise ValueError(f"slice {name!r} must provide one boolean value per row")
        masks[name] = mask

    overall = _evaluate(y_true, y_pred, weights, metrics, 1, errors)
    results = {
        name: _evaluate(
            y_true[mask], y_pred[mask], None if weights is None else weights[mask],
            metrics, min_samples, errors,
        )
        for name, mask in masks.items()
    }
    return SliceReport(overall=overall, by_slice=results)


def _evaluate(y_true, y_pred, weights, metrics, min_samples, errors) -> SliceMetrics:
    n_samples = len(y_true)
    weight_sum = None if weights is None else float(weights.sum())
    skipped = n_samples < min_samples or weight_sum == 0
    scores = dict.fromkeys(metrics, float("nan"))
    failures = {}
    kwargs = {} if weights is None else {"sample_weight": weights}
    if not skipped:
        for name, metric in metrics.items():
            try:
                value = metric(y_true, y_pred, **kwargs)
                if np.ndim(value) != 0:
                    raise ValueError("metric did not return a scalar")
                scores[name] = float(value)
            except ValueError as exc:
                if errors == "raise":
                    raise
                failures[name] = str(exc)
    return SliceMetrics(n_samples, weight_sum, scores, skipped, failures)

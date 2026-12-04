"""Evaluation helpers for predictive quantiles and intervals."""

from typing import NamedTuple

import numpy as np


class QuantileMetrics(NamedTuple):
    levels: np.ndarray
    pinball_loss: np.ndarray
    empirical_coverage: np.ndarray
    crossing_rate: float


class IntervalMetrics(NamedTuple):
    empirical_coverage: float
    mean_width: float
    mean_interval_score: float


def _validated_inputs(y, predictions, sample_weight):
    y = np.asarray(y, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if (
        y.ndim != 1 or y.size == 0 or predictions.ndim != 2
        or predictions.shape[0] != y.size or predictions.shape[1] == 0
        or not np.isfinite(y).all() or not np.isfinite(predictions).all()
    ):
        raise ValueError("Supply a finite target vector and matching rows of finite predictions.")
    weights = None
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=np.float64)
        if (
            weights.shape != y.shape or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.any(weights > 0)
        ):
            raise ValueError("Sample weights must be finite and nonnegative with positive total weight.")
        weights = weights / weights.max()
    return y, predictions, weights


def quantile_metrics(y, predictions, *, levels, sample_weight=None) -> QuantileMetrics:
    """Report pinball loss and empirical coverage per level, plus crossing rate.

    Each prediction column corresponds to the level in the same position.
    Empirical coverage counts targets at or below the predicted quantile.
    Crossing rate counts rows with decreasing predictions after ordering by level.
    """
    y, predictions, weights = _validated_inputs(y, predictions, sample_weight)
    levels = np.asarray(levels, dtype=np.float64)
    if (
        levels.shape != (predictions.shape[1],) or not ((0 < levels) & (levels < 1)).all()
        or np.unique(levels).size != levels.size
    ):
        raise ValueError("Supply one unique level in (0, 1) per prediction column.")

    residuals = y[:, None] - predictions
    loss = np.maximum(levels * residuals, (levels - 1) * residuals)
    crossings = np.any(np.diff(predictions[:, np.argsort(levels)], axis=1) < 0, axis=1)
    return QuantileMetrics(
        levels.copy(),
        np.average(loss, weights=weights, axis=0),
        np.average(residuals <= 0, weights=weights, axis=0),
        float(np.average(crossings, weights=weights)),
    )


def interval_metrics(y, bounds, *, coverage: float, sample_weight=None) -> IntervalMetrics:
    """Report empirical coverage, mean width and the mean interval score.

    Bounds are ordered lower and upper columns. The nominal ``coverage``
    determines how strongly the score penalizes misses beyond either bound.
    The returned ``empirical_coverage`` is the observed share of targets that
    fell inside the bounds. Lower interval scores are better.
    """
    y, bounds, weights = _validated_inputs(y, bounds, sample_weight)
    coverage = float(coverage)
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1.")
    if bounds.shape[1] != 2 or np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("bounds must contain ordered lower and upper columns.")

    lower, upper = bounds.T
    width = upper - lower
    miss = np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
    score = width + (2 / (1 - coverage)) * miss
    return IntervalMetrics(
        float(np.average((lower <= y) & (y <= upper), weights=weights)),
        float(np.average(width, weights=weights)),
        float(np.average(score, weights=weights)),
    )

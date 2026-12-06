"""Reliability measures for binary and multiclass probability predictions."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class CalibrationReport:
    """Top-label reliability bins and proper scores for probability forecasts."""

    bin_edges: np.ndarray
    bin_counts: np.ndarray
    bin_weight_fraction: np.ndarray
    bin_accuracy: np.ndarray
    bin_confidence: np.ndarray
    expected_calibration_error: float
    maximum_calibration_error: float
    brier_score: float
    log_loss: float


def classification_calibration(y, probabilities, *, classes, n_bins: int = 10, sample_weight=None) -> CalibrationReport:
    """Evaluate held-out probabilities in their explicit class order.

    Confidence bins partition the largest probability in each row. Empty
    bins, including bins with zero total weight, retain NaN accuracy and
    confidence. Brier score sums squared errors across classes per row. Log
    loss clips zero true-label probabilities at float64 machine epsilon.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, Integral) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    labels = np.asarray(classes, dtype=object)
    if labels.ndim != 1 or labels.size < 2 or len(set(labels)) != labels.size:
        raise ValueError("classes must be a vector of distinct labels in probability-column order.")
    outcomes = np.asarray(y, dtype=object)
    if outcomes.ndim != 1 or not outcomes.size:
        raise ValueError("y must be a nonempty vector of observed labels.")
    scores = np.asarray(probabilities, dtype=np.float64)
    if (
        scores.shape != (len(outcomes), len(labels)) or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1)) or not np.allclose(scores.sum(axis=1), 1.0)
    ):
        raise ValueError("Supply one finite, normalized probability row per observed label.")
    class_columns = {label: index for index, label in enumerate(labels)}
    try:
        columns = np.array([class_columns[label] for label in outcomes])
    except KeyError as error:
        raise ValueError("Observed labels must occur in classes.") from error

    weights = np.ones(len(outcomes)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    if (
        weights.shape != outcomes.shape or not np.isfinite(weights).all()
        or np.any(weights < 0) or not np.any(weights > 0)
    ):
        raise ValueError("Supply one finite nonnegative weight per row, with positive total weight.")
    weights = weights / weights.max()
    weights /= weights.sum()

    dominant = scores.argmax(axis=1)
    rows = np.arange(len(scores))
    confidence = scores[rows, dominant]
    correct = dominant == columns
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.minimum(np.searchsorted(edges, confidence, side="right") - 1, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    mass = np.bincount(bins, weights=weights, minlength=n_bins)
    nonempty = mass > 0
    bin_accuracy = np.full(n_bins, np.nan)
    bin_confidence = np.full(n_bins, np.nan)
    bin_accuracy[nonempty] = np.bincount(bins, weights=weights * correct, minlength=n_bins)[nonempty] / mass[nonempty]
    bin_confidence[nonempty] = np.bincount(bins, weights=weights * confidence, minlength=n_bins)[nonempty] / mass[nonempty]
    gap = np.abs(bin_accuracy[nonempty] - bin_confidence[nonempty])

    observed = scores[rows, columns]
    brier = np.maximum(0, np.square(scores).sum(axis=1) - 2 * observed + 1)
    negative_log = -np.log(np.maximum(observed, np.finfo(np.float64).eps))
    return CalibrationReport(
        bin_edges=edges,
        bin_counts=counts,
        bin_weight_fraction=mass,
        bin_accuracy=bin_accuracy,
        bin_confidence=bin_confidence,
        expected_calibration_error=float(gap @ mass[nonempty]),
        maximum_calibration_error=float(gap.max()),
        brier_score=float(brier @ weights),
        log_loss=float(negative_log @ weights),
    )

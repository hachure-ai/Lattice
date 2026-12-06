"""Approximate sample weighting through replicated inference-context rows."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length


@dataclass(frozen=True)
class WeightedContextFit:
    """A fitted estimator and the original row index of each context draw."""

    estimator: object
    indices: np.ndarray


def weighted_context_indices(sample_weight, *, n_draws=None, random_state=None) -> np.ndarray:
    """Draw context indices by systematic resampling of nonnegative weights.

    One random offset places equally spaced draws on the cumulative weight
    axis. Positive-weight rows may repeat; zero-weight rows are omitted. The
    indices retain original row order and use one draw per original row by
    default. Multiplying all weights by a common factor preserves the draws.
    """
    weights = np.asarray(sample_weight, dtype=np.float64)
    if (
        weights.ndim != 1 or not weights.size or not np.isfinite(weights).all()
        or np.any(weights < 0) or not np.any(weights > 0)
    ):
        raise ValueError("Supply a finite nonnegative weight vector with positive total weight.")
    n_draws = len(weights) if n_draws is None else n_draws
    if isinstance(n_draws, bool) or not isinstance(n_draws, Integral) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer.")
    active = np.flatnonzero(weights > 0)
    cumulative = np.cumsum(weights[active] / weights.max())
    cumulative /= cumulative[-1]
    offset = np.random.default_rng(random_state).random()
    draws = np.minimum((np.arange(n_draws) + offset) / n_draws, np.nextafter(1.0, 0.0))
    return active[np.searchsorted(cumulative, draws, side="right")]


def fit_weighted_context(estimator, X, y, *, sample_weight, n_draws=None, random_state=None) -> WeightedContextFit:
    """Fit a clone on a resampled approximation of the weighted context.

    For classifiers, each class with positive total weight must occur in the
    sampled context. Increase ``n_draws`` if the budget omits one. The fitted
    estimator uses its ordinary inference API.
    """
    weights = np.asarray(sample_weight, dtype=np.float64)
    targets = np.asarray(y)
    if targets.ndim != 1:
        raise ValueError("y must contain one target per row.")
    check_consistent_length(X, targets, weights)
    indices = weighted_context_indices(weights, n_draws=n_draws, random_state=random_state)
    sampled_targets = targets[indices]
    if is_classifier(estimator) and not np.array_equal(
        unique_labels(sampled_targets), unique_labels(targets[weights > 0]),
    ):
        raise ValueError("The draws omit a positive-weight class. Increase n_draws.")

    rows = X.iloc[indices] if hasattr(X, "iloc") else np.asarray(X)[indices]
    fitted = clone(estimator).fit(rows, sampled_targets)
    return WeightedContextFit(fitted, indices)

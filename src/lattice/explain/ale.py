"""First-order accumulated local effects for fitted tabular predictors."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class AccumulatedLocalEffects:
    """Centered effects at bin edges and local differences within each bin."""

    feature: Hashable
    bin_edges: np.ndarray
    effects: np.ndarray
    local_effects: np.ndarray
    bin_counts: np.ndarray
    n_excluded: int


def accumulated_local_effects(
    predict: Callable,
    X,
    *,
    feature: Hashable,
    n_bins: int = 20,
    bin_edges=None,
    sample_weight=None,
    batch_size: int = 512,
) -> AccumulatedLocalEffects:
    """Estimate how a numeric feature affects a fitted scalar predictor locally.

    Choose a DataFrame column label or zero-based array position. For each
    row, change only the selected feature to the two edges of its observed
    bin. Average the prediction differences within bins, accumulate them, and
    center the result over the reference rows. Automatic edges are based on
    the observed quantiles. Explicit edges must cover all included values and
    put observations in every resulting bin. The upper edge belongs to its
    bin, and the lowest edge also belongs to the first bin.

    Rows with missing selected features or zero sample weight are excluded.
    For a constant feature, the repeated edge has a zero effect. The prediction
    callable receives batches of at most ``batch_size`` rows.
    """
    if not callable(predict):
        raise ValueError("predict must be callable")
    if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if bin_edges is None and (
        not isinstance(n_bins, Integral) or isinstance(n_bins, bool) or n_bins < 1
    ):
        raise ValueError("n_bins must be a positive integer")

    is_frame = hasattr(X, "columns") and hasattr(X, "iloc")
    table = X if is_frame else np.asarray(X)
    if table.ndim != 2 or min(table.shape) == 0:
        raise ValueError("X must be a nonempty two-dimensional table")
    if is_frame:
        if not table.columns.is_unique or feature not in tuple(table.columns):
            raise ValueError("X must have unique column names and contain the selected feature")
        column = table[feature]
        if column.dtype.kind not in "iuf":
            raise ValueError("the selected feature must be numeric")
        values = column.to_numpy(dtype=float, na_value=np.nan)
    else:
        if (
            not isinstance(feature, Integral) or isinstance(feature, (bool, np.bool_))
            or not 0 <= feature < table.shape[1]
        ):
            raise ValueError("array features must be valid zero-based integer positions")
        column = table[:, feature]
        if column.dtype.kind not in "iuf" and not all(
            value is None or (isinstance(value, Real) and not isinstance(value, (bool, np.bool_)))
            for value in column
        ):
            raise ValueError("the selected feature must be numeric")
        values = np.asarray(column, dtype=float)
    if np.isinf(values).any():
        raise ValueError("the selected feature must not contain infinite values")

    weights = np.ones(len(values)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if weights.shape != (len(values),) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("sample_weight must provide one finite nonnegative weight per row")
    observed = np.flatnonzero(np.isfinite(values) & (weights > 0))
    if len(observed) == 0:
        raise ValueError("the selected feature must have an observed value with positive weight")
    included = values[observed]
    weights = weights[observed]
    weights = np.maximum(weights / weights.max(), np.finfo(float).tiny)
    n_excluded = len(values) - len(observed)
    if bin_edges is None:
        edges = _quantile_edges(included, weights, min(n_bins, len(included)))
        if len(edges) == 1:
            return AccumulatedLocalEffects(
                feature, np.repeat(edges, 2), np.zeros(2), np.zeros(1), np.array([len(observed)]), n_excluded,
            )
    else:
        edges = np.asarray(bin_edges, dtype=float)
        if (
            edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(edges[1:] <= edges[:-1])
            or edges[0] > included.min() or edges[-1] < included.max()
        ):
            raise ValueError("bin_edges must be finite, increasing, and span the observed values")

    assignments = np.searchsorted(edges[1:-1], included, side="left")
    n_intervals = len(edges) - 1
    counts = np.bincount(assignments, minlength=n_intervals)
    mass = np.bincount(assignments, weights=weights, minlength=n_intervals)
    if np.any(counts == 0):
        raise ValueError("every bin must contain at least one observation")

    deltas = np.empty(len(observed))
    for start in range(0, len(observed), batch_size):
        end = min(start + batch_size, len(observed))
        rows = observed[start:end]
        if is_frame:
            modified = table.iloc[rows].copy()
        else:
            dtype = object if table.dtype.kind in "OSU" else np.result_type(table.dtype, float)
            modified = table[rows].astype(dtype, copy=False)
        bins = assignments[start:end]
        lower = _evaluate(predict, modified, feature, edges[bins], is_frame)
        upper = _evaluate(predict, modified, feature, edges[bins + 1], is_frame)
        deltas[start:end] = upper - lower

    local = np.bincount(assignments, weights=weights * deltas, minlength=n_intervals) / mass
    cumulative = np.r_[0.0, np.cumsum(local)]
    centered = cumulative - np.average(cumulative[1:], weights=mass)
    return AccumulatedLocalEffects(feature, edges.copy(), centered, local, counts, n_excluded)


def _quantile_edges(values, weights, n_bins):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    targets = np.linspace(0, cumulative[-1], n_bins + 1)
    indices = np.searchsorted(cumulative, targets, side="left")
    indices[-1] = len(values) - 1
    return np.unique(values[order[indices]])


def _evaluate(predict, table, feature, replacements, is_frame):
    if is_frame:
        table[feature] = replacements
    else:
        table[:, feature] = replacements
    result = np.array(predict(table), dtype=float, copy=True)
    if result.shape != (len(table),) or not np.isfinite(result).all():
        raise ValueError("predict must provide one finite scalar per input row")
    return result

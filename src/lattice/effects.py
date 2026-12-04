"""Model-agnostic partial dependence and individual response curves."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class FeatureEffects:
    """Grid axes, average responses and optional individual responses."""

    features: tuple
    grid_values: tuple[np.ndarray, ...]
    average: np.ndarray
    individual: np.ndarray | None


def partial_dependence(
    predict, X, *, features, grid_values=None, grid_resolution: int = 20,
    sample_weight=None, return_ice: bool = False, cell_batch_size: int = 32,
) -> FeatureEffects:
    """Evaluate one or two numeric features on a grid of counterfactual values.

    Pass a scalar-output prediction callable and a reference table. Only the
    selected features change; all other columns stay as observed. Use column
    labels for DataFrames and positional indices for arrays. Without explicit
    axes, use the observed distinct levels when they fit in the grid, or an
    evenly spaced grid between the 5th and 95th feature percentiles.

    The average response has one dimension per feature. With ``return_ice``,
    individual responses have a leading reference-row dimension. Grid cells are
    scored ``cell_batch_size`` at a time, so each prediction batch holds
    ``cell_batch_size * len(X)`` counterfactual rows.
    """
    is_frame = hasattr(X, "columns") and hasattr(X, "iloc")
    data = X if is_frame else np.asarray(X, dtype=np.float64)
    if data.ndim != 2 or min(data.shape) == 0:
        raise ValueError("X must be a nonempty two-dimensional table.")
    selected = (features,) if isinstance(features, (str, Integral)) else tuple(features)
    if not 1 <= len(selected) <= 2 or len(set(selected)) != len(selected):
        raise ValueError("Select one or two distinct features.")
    if is_frame:
        if not data.columns.is_unique or any(feature not in data.columns for feature in selected):
            raise ValueError("X must have unique column names and contain the selected features.")
    elif any(
        isinstance(feature, bool) or not isinstance(feature, Integral)
        or not 0 <= feature < data.shape[1] for feature in selected
    ):
        raise ValueError("Array features must be valid zero-based integer indices.")

    supplied = None if grid_values is None else tuple(grid_values)
    if supplied is not None and len(supplied) != len(selected):
        raise ValueError("Supply one grid axis per selected feature.")
    if supplied is None and (
        isinstance(grid_resolution, bool) or not isinstance(grid_resolution, Integral)
        or grid_resolution < 2
    ):
        raise ValueError("grid_resolution must be an integer at least 2.")
    if (
        isinstance(cell_batch_size, bool) or not isinstance(cell_batch_size, Integral)
        or cell_batch_size < 1
    ):
        raise ValueError("cell_batch_size must be a positive integer.")
    axes = []
    for index, feature in enumerate(selected):
        column = data[feature] if is_frame else data[:, feature]
        if getattr(column.dtype, "kind", "") not in ("i", "u", "f"):
            raise ValueError("Partial dependence features must be numeric.")
        if supplied is None:
            values = np.asarray(column, dtype=np.float64)
            observed = np.unique(values[np.isfinite(values)])
            if observed.size == 0:
                raise ValueError("Automatic grids require observed feature values.")
            if observed.size <= grid_resolution:
                axis = observed
            else:
                low, high = np.quantile(values[np.isfinite(values)], [0.05, 0.95])
                axis = np.unique(np.linspace(low, high, grid_resolution))
        else:
            axis = np.asarray(supplied[index], dtype=np.float64)
            if axis.ndim != 1 or axis.size == 0 or not np.isfinite(axis).all():
                raise ValueError("Each grid axis must be a nonempty vector of finite values.")
        axes.append(axis.copy())

    weights = None
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=np.float64)
        if (
            weights.shape != (len(data),) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.any(weights > 0)
        ):
            raise ValueError("Supply one finite nonnegative weight per row, with positive total weight.")
        weights = weights / weights.max()

    shape = tuple(map(len, axes))
    average = np.empty(shape)
    individual = np.empty((len(data), *shape)) if return_ice else None
    positions = {
        feature: (data.columns.get_loc(feature) if is_frame else feature)
        for feature in selected
    }
    n_rows = len(data)
    cells = list(np.ndindex(shape))
    for start in range(0, len(cells), cell_batch_size):
        chunk = cells[start:start + cell_batch_size]
        if is_frame:
            batch = data.iloc[np.tile(np.arange(n_rows), len(chunk))].reset_index(drop=True)
        else:
            batch = np.tile(data, (len(chunk), 1))
        for offset, cell in enumerate(chunk):
            rows = slice(offset * n_rows, (offset + 1) * n_rows)
            for feature, axis, position in zip(selected, axes, cell):
                if is_frame:
                    batch.iloc[rows, positions[feature]] = axis[position]
                else:
                    batch[rows, positions[feature]] = axis[position]
        scores = np.asarray(predict(batch), dtype=np.float64)
        if scores.shape != (len(chunk) * n_rows,) or not np.isfinite(scores).all():
            raise ValueError("predict must return one finite scalar score per input row.")
        scores = scores.reshape(len(chunk), n_rows)
        for offset, cell in enumerate(chunk):
            average[cell] = np.average(scores[offset], weights=weights)
            if individual is not None:
                individual[(slice(None), *cell)] = scores[offset]
    return FeatureEffects(selected, tuple(axes), average, individual)

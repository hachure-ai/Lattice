"""Apply monotonic constraints to a fitted scalar predictor."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from numbers import Integral, Real
from typing import Literal

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass(frozen=True)
class MonotoneConstraint:
    """An increasing (+1) or decreasing (-1) constraint on a numeric grid."""

    grid: Sequence[float]
    direction: Literal[-1, 1] = 1


class MonotonePredictor:
    """Constrain point predictions using per-row grid evaluations.

    Supply a deterministic row-wise predictor and a mapping from feature names
    or zero-based column indices to constraints. For each query, keep all
    unrestricted features fixed and evaluate the predictor at the Cartesian
    grid of the constrained features. Use the midpoint of monotone upper and
    lower envelopes, then interpolate linearly along each constrained axis.
    Predictions are constant beyond each end of the specified grid.

    The result is monotone in each constrained feature when all other features
    stay fixed. Runtime grows with the number of grid points. ``batch_size``
    caps the number of expanded rows passed to the base predictor at once.
    """

    def __init__(
        self,
        predict: Callable,
        *,
        constraints: Mapping[Hashable, MonotoneConstraint],
        batch_size: int = 4096,
        max_grid_points: int = 4096,
    ):
        if not callable(predict):
            raise ValueError("predict must be callable")
        if not isinstance(constraints, Mapping) or not constraints:
            raise ValueError("constraints must map features to MonotoneConstraint objects")
        for value, name in ((batch_size, "batch_size"), (max_grid_points, "max_grid_points")):
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        grids, decreasing = [], []
        for axis, constraint in enumerate(constraints.values(), start=1):
            if not isinstance(constraint, MonotoneConstraint):
                raise ValueError("constraints must contain MonotoneConstraint objects")
            direction = constraint.direction
            if not isinstance(direction, Integral) or isinstance(direction, bool) or direction not in (-1, 1):
                raise ValueError("constraint direction must be -1 or 1")
            grid = np.asarray(constraint.grid, dtype=float)
            if (
                grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
                or np.any(grid[1:] <= grid[:-1])
            ):
                raise ValueError("each grid must have at least two finite, strictly increasing values")
            grids.append(grid.copy())
            if direction < 0:
                decreasing.append(axis)
        sizes = tuple(map(len, grids))
        if prod(sizes) > max_grid_points:
            raise ValueError("the Cartesian grid exceeds max_grid_points")

        self._predict = predict
        self._features = tuple(constraints)
        self._grids = tuple(grids)
        self._grid_shape = sizes
        self._decreasing_axes = tuple(decreasing)
        self._grid_points = np.stack(np.meshgrid(*grids, indexing="ij"), axis=-1).reshape(-1, len(grids))
        self._batch_size = batch_size

    def predict(self, X) -> np.ndarray:
        """Return constrained scalar predictions for a DataFrame or an array."""
        is_frame = hasattr(X, "columns") and hasattr(X, "iloc")
        data = X if is_frame else np.asarray(X)
        if data.ndim != 2 or data.shape[1] == 0:
            raise ValueError("X must be a two-dimensional table with at least one feature")

        names = tuple(data.columns) if is_frame else tuple(range(data.shape[1]))
        if len(set(names)) != len(names) or any(feature not in names for feature in self._features):
            raise ValueError("X must have unique columns and contain the constrained features")
        if not is_frame and any(
            not isinstance(feature, Integral) or isinstance(feature, (bool, np.bool_))
            for feature in self._features
        ):
            raise ValueError("array features must be integer positions")

        positions = [names.index(feature) for feature in self._features]
        query = [_numeric_column(data, index, is_frame) for index in positions]
        coordinates = [
            np.interp(values, grid, np.arange(len(grid))) for values, grid in zip(query, self._grids)
        ]
        n_grid = len(self._grid_points)
        rows_per_batch = max(1, self._batch_size // n_grid)
        result = np.empty(len(data))
        for start in range(0, len(data), rows_per_batch):
            stop = min(start + rows_per_batch, len(data))
            raw = self._grid_predictions(data, is_frame, positions, start, stop)
            monotone = _monotone_envelope(raw, self._decreasing_axes)
            lookup = np.vstack((np.arange(stop - start), [axis[start:stop] for axis in coordinates]))
            result[start:stop] = map_coordinates(monotone, lookup, order=1, mode="nearest", prefilter=False)
        return result

    def _grid_predictions(self, data, is_frame, positions, start, stop):
        n_grid = len(self._grid_points)
        scores = np.empty((stop - start) * n_grid)
        for offset in range(0, len(scores), self._batch_size):
            end = min(offset + self._batch_size, len(scores))
            source, grid = np.divmod(np.arange(offset, end), n_grid)
            source += start
            replacement = self._grid_points[grid]
            if is_frame:
                modified = data.iloc[source].copy()
                for position, values in zip(positions, replacement.T):
                    modified[data.columns[position]] = values
            else:
                dtype = object if data.dtype.kind in "OSU" else np.result_type(data.dtype, float)
                modified = data[source].astype(dtype, copy=False)
                modified[:, positions] = replacement
            predicted = np.asarray(self._predict(modified), dtype=float)
            if predicted.shape != (end - offset,) or not np.isfinite(predicted).all():
                raise ValueError("predict must return one finite scalar per input row")
            scores[offset:end] = predicted
        return scores.reshape(stop - start, *self._grid_shape)


def _numeric_column(data, index, is_frame):
    if is_frame:
        column = data.iloc[:, index]
        if column.dtype.kind not in "iuf":
            raise ValueError("constrained features must be numeric")
        values = column.to_numpy(dtype=float, na_value=np.nan)
    else:
        column = data[:, index]
        if column.dtype.kind not in "iuf" and not all(
            isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) for value in column
        ):
            raise ValueError("constrained features must be numeric")
        values = column.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("constrained features must have finite query values")
    return values


def _monotone_envelope(predictions, decreasing_axes):
    oriented = np.flip(predictions, axis=decreasing_axes)
    upper = lower = oriented
    for axis in range(1, predictions.ndim):
        upper = np.maximum.accumulate(upper, axis=axis)
        lower = np.flip(np.minimum.accumulate(np.flip(lower, axis=axis), axis=axis), axis=axis)
    return np.flip(0.5 * lower + 0.5 * upper, axis=decreasing_axes)

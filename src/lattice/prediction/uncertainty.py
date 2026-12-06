"""Variance decomposition for regression ensembles."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from sklearn.utils import _safe_indexing

from .. import LatticeRegressor
from .._sklearn.sklearn_utils import _num_samples
from ..ensemble.ensemble_members import predict_ensemble_members

__all__ = ["RegressionUncertainty", "decompose_regression_uncertainty", "predict_regression_uncertainty"]


@dataclass(frozen=True)
class RegressionUncertainty:
    """One mixture mean and three variance components per query row.

    ``within_member_variance`` averages the members' distribution variances.
    ``between_member_variance`` measures dispersion of the member means.
    Their sum is ``total_variance``. The variance components are in squared
    target units.
    """

    mean: np.ndarray
    within_member_variance: np.ndarray
    between_member_variance: np.ndarray
    total_variance: np.ndarray


def _finite_array(values, name: str) -> np.ndarray:
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real-valued")
    result = np.asarray(values, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _normalized_weights(weights, shape: tuple[int, int]) -> np.ndarray:
    if weights is None:
        return np.broadcast_to(1 / shape[1], shape)
    weights = _finite_array(weights, "weights")
    if weights.shape == (shape[1],):
        weights = weights[None, :]
    elif weights.shape != shape:
        raise ValueError("weights must have shape (members,) or (rows, members)")
    maximum = weights.max(axis=1, keepdims=True)
    if (weights < 0).any() or (maximum == 0).any():
        raise ValueError("weights must be nonnegative with positive weight for at least one member in each row")
    scaled = weights / maximum
    normalized = scaled / scaled.sum(axis=1, keepdims=True)
    return np.broadcast_to(normalized, shape)


def decompose_regression_uncertainty(member_means, member_variances, *, weights=None) -> RegressionUncertainty:
    """Calculate the law of total variance for a mixture of regression members.

    Both inputs have shape ``(rows, members)``. Use zero variance for a
    deterministic member. Supply one weight vector for all rows or one
    vector per row. Weights default to equal contributions and are normalized
    per row.
    """
    means = _finite_array(member_means, "member_means")
    variances = _finite_array(member_variances, "member_variances")
    if means.ndim != 2 or not means.shape[1] or variances.shape != means.shape:
        raise ValueError("member_means and member_variances must have the same shape (rows, members)")
    if (variances < 0).any():
        raise ValueError("member_variances must be nonnegative")
    normalized = _normalized_weights(weights, means.shape)

    # Work around a member mean so large target offsets do not obscure spread.
    origin = means[np.arange(len(means)), normalized.argmax(axis=1)]
    active = normalized > 0
    displacement = np.zeros_like(means)
    with np.errstate(over="ignore", invalid="ignore"):
        np.subtract(means, origin[:, None], out=displacement, where=active)
        shift = np.sum(normalized * displacement, axis=1)
        mean = origin + shift
        within = np.sum(normalized * variances, axis=1)
        np.subtract(displacement, shift[:, None], out=displacement, where=active)
        between = np.sum((np.sqrt(normalized) * displacement) ** 2, axis=1)
        total = within + between
    if not np.isfinite(total).all() or not np.isfinite(mean).all():
        raise ValueError("The mixture moments exceed the range of finite floating-point values")
    return RegressionUncertainty(mean, within, between, total)


@torch.inference_mode()
def _quantile_moments(regressor: LatticeRegressor, quantiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    knots = torch.as_tensor(quantiles, dtype=torch.float64)
    origin = knots[..., knots.shape[-1] // 2]
    if knots.shape[-1] == 1:
        return origin.numpy(), torch.zeros_like(origin).numpy()
    distribution = regressor.model_.quantile_dist(knots - origin.unsqueeze(-1))
    return (distribution.mean() + origin).numpy(), distribution.variance().numpy()


def predict_regression_uncertainty(
    regressor: LatticeRegressor, X, *, weights=None, batch_rows: int = 128,
) -> RegressionUncertainty:
    """Calculate variance components from a fitted Lattice ensemble.

    Each member distribution uses the checkpoint's quantile grid, interpolation,
    and tail extrapolation in the original target units. The result describes
    the chosen mixture of ensemble views. The usual regressor prediction uses
    its configured aggregation and may produce different statistics.
    ``batch_rows`` limits the number of rows whose member quantiles are held
    at once.
    """
    if not isinstance(regressor, LatticeRegressor):
        raise TypeError("regressor must be a fitted LatticeRegressor")
    if isinstance(batch_rows, bool) or not isinstance(batch_rows, Integral) or batch_rows < 1:
        raise ValueError("batch_rows must be a positive integer")
    n_rows = _num_samples(X)
    if n_rows == 0:
        raise ValueError("predict_regression_uncertainty requires at least one query row")
    if weights is not None:
        weights = _finite_array(weights, "weights")
        if weights.ndim not in (1, 2) or (weights.ndim == 2 and len(weights) != n_rows):
            raise ValueError("weights must have shape (members,) or (rows, members)")

    mean = np.empty(n_rows)
    within = np.empty(n_rows)
    between = np.empty(n_rows)
    for start in range(0, n_rows, batch_rows):
        rows = slice(start, start + batch_rows)
        chunk = _safe_indexing(X, rows)
        members = predict_ensemble_members(regressor, chunk, return_quantiles=True, batch_rows=batch_rows)
        means, variances = _quantile_moments(regressor, members.quantiles)
        chunk_weights = weights[rows] if weights is not None and weights.ndim == 2 else weights
        summary = decompose_regression_uncertainty(means, variances, weights=chunk_weights)
        mean[rows] = summary.mean
        within[rows] = summary.within_member_variance
        between[rows] = summary.between_member_variance
    return RegressionUncertainty(mean, within, between, within + between)

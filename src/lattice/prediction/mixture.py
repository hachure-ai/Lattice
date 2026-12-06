"""CDFs, quantiles, and draws from mixtures of regression ensemble members."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import torch

from .. import LatticeRegressor
from ..ensemble.ensemble_members import predict_ensemble_members
from .uncertainty import _finite_array, _normalized_weights

__all__ = ["MixturePredictiveDistribution", "predict_mixture_distribution"]


def _validate_batch_rows(batch_rows: int) -> None:
    if isinstance(batch_rows, bool) or not isinstance(batch_rows, Integral) or batch_rows < 1:
        raise ValueError("batch_rows must be a positive integer")


def _member_icdf(distribution, origin: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    if distribution is None:
        return origin.unsqueeze(-1).expand(*origin.shape, levels.shape[-1])
    return distribution.icdf(levels) + origin.unsqueeze(-1)


def _mixture_cdf(distribution, origin: torch.Tensor, weights: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    offsets = values.unsqueeze(1) - origin.unsqueeze(-1)
    probabilities = (offsets >= 0).to(values.dtype) if distribution is None else distribution.cdf(offsets)
    mass = torch.where(weights.unsqueeze(-1) > 0, probabilities * weights.unsqueeze(-1), 0)
    cdf = mass.sum(dim=1) / weights.sum(dim=1, keepdim=True)
    if not torch.isfinite(cdf).all():
        raise ValueError("The member distributions returned nonfinite cumulative probabilities")
    return cdf.clamp(0, 1)


def _mixture_icdf(distribution, origin: torch.Tensor, weights: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    if distribution is None:
        points, order = origin.sort(dim=1)
        cumulative = weights.gather(1, order).cumsum(dim=1)
        cumulative = cumulative / cumulative[:, -1:]
        indices = torch.searchsorted(cumulative.contiguous(), levels.expand(len(points), -1).contiguous())
        return points.gather(1, indices)

    member_quantiles = _member_icdf(distribution, origin, levels)
    active = weights.unsqueeze(-1) > 0
    lo = torch.where(active, member_quantiles, torch.inf).amin(dim=1)
    hi = torch.where(active, member_quantiles, -torch.inf).amax(dim=1)
    if not (torch.isfinite(lo).all() and torch.isfinite(hi).all()):
        raise ValueError("The member distributions returned nonfinite quantiles")

    # The member quantiles provide a starting bracket. Expand it if a tail
    # limit or a repeated knot prevents a strict bracket for the inverse CDF.
    step = torch.maximum(hi - lo, torch.maximum(lo.abs(), hi.abs()) * (4 * torch.finfo(lo.dtype).eps))
    step = step.clamp_min(1.0)
    for _ in range(64):
        move_low = _mixture_cdf(distribution, origin, weights, lo) >= levels
        move_high = _mixture_cdf(distribution, origin, weights, hi) < levels
        if not (move_low | move_high).any():
            break
        lo = torch.where(move_low, lo - step, lo)
        hi = torch.where(move_high, hi + step, hi)
        step = step * 2
    else:
        raise ValueError("Could not bracket the requested probability levels in the mixture CDF")

    for _ in range(80):
        middle = lo * 0.5 + hi * 0.5
        if ((middle == lo) | (middle == hi)).all():
            break
        upper = _mixture_cdf(distribution, origin, weights, middle) >= levels
        lo = torch.where(upper, lo, middle)
        hi = torch.where(upper, middle, hi)
    return hi


class MixturePredictiveDistribution:
    """A snapshot of a weighted mixture over the fitted regression members.

    CDF queries average the member CDFs; quantiles invert that average. Member
    weights can be shared across rows or set separately per row. The snapshot
    uses each member's native quantile interpolation and tail extrapolation.
    The methods reuse predictions and do not invoke the fitted estimator.
    The snapshot keeps the member quantiles for all query rows in memory.
    """

    def __init__(self, member_quantiles, quantile_distribution, *, weights=None, batch_rows: int = 128):
        _validate_batch_rows(batch_rows)
        quantiles = np.asarray(member_quantiles)
        if quantiles.ndim != 3 or not all(quantiles.shape):
            raise ValueError("member_quantiles must have a nonempty shape (rows, members, quantiles)")
        if quantiles.dtype.kind not in "fiu" or not np.isfinite(quantiles).all():
            raise ValueError("member_quantiles must be real and finite")
        self._quantiles = quantiles.copy()
        self._weights = _normalized_weights(weights, quantiles.shape[:2])
        self._distribution_factory = quantile_distribution
        self._batch_rows = batch_rows

    def _batches(self):
        for start in range(0, len(self._quantiles), self._batch_rows):
            rows = slice(start, start + self._batch_rows)
            knots = torch.tensor(self._quantiles[rows], dtype=torch.float64)
            origin = knots[..., knots.shape[-1] // 2]
            distribution = None if knots.shape[-1] == 1 else self._distribution_factory(knots - origin.unsqueeze(-1))
            yield rows, distribution, origin, torch.tensor(self._weights[rows])

    @torch.inference_mode()
    def _evaluate_cdf(self, values: np.ndarray) -> np.ndarray:
        result = np.empty(values.shape)
        for rows, distribution, origin, weights in self._batches():
            result[rows] = _mixture_cdf(distribution, origin, weights, torch.tensor(values[rows])).numpy()
        return result

    def cdf(self, thresholds) -> np.ndarray:
        """Return the CDF at one common threshold or at one threshold per row."""
        values = _finite_array(thresholds, "thresholds")
        if values.ndim == 0:
            values = np.broadcast_to(values, (len(self._quantiles),))
        if values.shape != (len(self._quantiles),):
            raise ValueError("Supply a scalar threshold or one threshold per row")
        return self._evaluate_cdf(values[:, None])[:, 0]

    def cdf_grid(self, thresholds) -> np.ndarray:
        """Return CDF values at a shared threshold grid for every row."""
        values = _finite_array(thresholds, "thresholds")
        if values.ndim != 1 or not len(values):
            raise ValueError("thresholds must be a nonempty one-dimensional grid")
        return self._evaluate_cdf(np.broadcast_to(values, (len(self._quantiles), len(values))))

    def exceedance_probability(self, thresholds) -> np.ndarray:
        """Return the probability of exceeding a common or per-row threshold."""
        return 1 - self.cdf(thresholds)

    @torch.inference_mode()
    def quantile(self, levels) -> np.ndarray:
        """Return quantiles at a scalar level or a vector shared across rows."""
        values = _finite_array(levels, "levels")
        if values.ndim > 1 or not values.size or not np.all((values > 0) & (values < 1)):
            raise ValueError("levels must contain probabilities strictly between zero and one")
        probabilities = torch.as_tensor(np.atleast_1d(values))
        result = np.empty((len(self._quantiles), probabilities.numel()))
        for rows, distribution, origin, weights in self._batches():
            result[rows] = _mixture_icdf(distribution, origin, weights, probabilities).numpy()
        return result[:, 0] if values.ndim == 0 else result

    @torch.inference_mode()
    def sample(self, n_samples: int, *, random_state=None) -> np.ndarray:
        """Choose members by weight and draw via their native inverse CDFs."""
        if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        rng = np.random.default_rng(random_state)
        result = np.empty((len(self._quantiles), n_samples))
        for rows, distribution, origin, weights in self._batches():
            uniforms = rng.random((len(origin), n_samples, 2))
            cumulative = np.cumsum(weights.numpy(), axis=1)
            cumulative /= cumulative[:, -1:]
            selected = np.stack([
                np.searchsorted(cdf, draws, side="right") for cdf, draws in zip(cumulative, uniforms[..., 0])
            ])
            levels = torch.tensor(uniforms[..., 1]).unsqueeze(1).expand(-1, origin.shape[1], -1)
            draws = _member_icdf(distribution, origin, levels)
            result[rows] = draws.gather(1, torch.from_numpy(selected).unsqueeze(1)).squeeze(1).numpy()
        return result


def predict_mixture_distribution(
    regressor: LatticeRegressor, X, *, weights=None, batch_rows: int = 128,
) -> MixturePredictiveDistribution:
    """Capture a fitted Lattice regressor's member distributions in query order."""
    if not isinstance(regressor, LatticeRegressor):
        raise TypeError("regressor must be a fitted LatticeRegressor")
    _validate_batch_rows(batch_rows)
    members = predict_ensemble_members(regressor, X, return_quantiles=True, batch_rows=batch_rows)
    return MixturePredictiveDistribution(
        members.quantiles, regressor.model_.quantile_dist, weights=weights, batch_rows=batch_rows,
    )

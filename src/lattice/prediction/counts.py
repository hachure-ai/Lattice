"""Exposure-aware prediction of nonnegative integer counts."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from typing import Any

import numpy as np
from scipy.stats import nbinom, poisson
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils import _safe_indexing
from sklearn.utils.validation import check_is_fitted

from .._sklearn.sklearn_utils import _get_feature_names, _num_features, _num_samples, validate_data

__all__ = ["CountRegressor"]


def _real_array(value: Any, name: str) -> np.ndarray:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real-valued")
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc


def _exposure(value: Any, n_rows: int) -> np.ndarray:
    result = _real_array(value, "exposure")
    if not np.isfinite(result).all() or (result < 0).any():
        raise ValueError("exposure must be finite and nonnegative")
    if result.ndim == 0:
        return np.full(n_rows, result.item())
    if result.shape != (n_rows,):
        raise ValueError("exposure must be a scalar or contain one value per row")
    return result


def _counts(y: Any, name: str) -> np.ndarray:
    counts = _real_array(y, name)
    if not np.all(np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))):
        raise ValueError(f"{name} must contain nonnegative integer counts")
    return counts


def _observed(y: Any, exposure: Any, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    counts = _counts(y, "y")
    if counts.shape != (n_rows,) or not n_rows:
        raise ValueError("y must contain one observed count per input row")
    duration = _exposure(exposure, n_rows)
    if ((duration == 0) & (counts != 0)).any():
        raise ValueError("Rows with zero exposure must have zero observed counts")
    return counts, duration


def _weights(weights: Any, n_rows: int) -> np.ndarray | None:
    if weights is None:
        return None
    result = _real_array(weights, "sample_weight")
    if result.shape != (n_rows,) or not np.isfinite(result).all() or (result < 0).any() or not result.any():
        raise ValueError("sample_weight must contain one finite nonnegative weight per row and some positive weight")
    return result


class CountRegressor(RegressorMixin, BaseEstimator):
    """Fit a per-unit rate with a single-target regressor such as LatticeRegressor.

    ``exposure`` is an observation span or amount, with one unit per row by
    default. The estimator fits observed counts divided by exposure. Predicted
    rates are bounded below by ``min_rate`` and multiplied by the requested
    exposure to obtain expected counts. The rate is assumed to be constant
    over the requested exposure for the supplied covariates.

    With ``dispersion=0`` the predicted count follows a Poisson distribution.
    A positive dispersion uses a negative binomial with variance
    ``mean + dispersion * mean**2``. The dispersion can also be estimated on
    held-out observations with ``calibrate_dispersion``.
    """

    def __init__(self, estimator: Any, *, dispersion: float = 0.0, min_rate: float = 0.0):
        self.estimator = estimator
        self.dispersion = dispersion
        self.min_rate = min_rate

    def fit(
        self, X: Any, y: Any, *, exposure: float | Sequence[float] = 1.0,
        sample_weight: Any = None, **fit_params: Any,
    ) -> CountRegressor:
        """Fit the rate, dropping zero-exposure rows.

        Provide ``sample_weight`` if the base estimator accepts it. Exposure
        controls the rate denominator. It is only used as a weight when
        explicitly passed through ``sample_weight``.
        """
        n_rows = _num_samples(X)
        counts, duration = _observed(y, exposure, n_rows)
        weights = _weights(sample_weight, n_rows)
        for name, value in (("dispersion", self.dispersion), ("min_rate", self.min_rate)):
            if not isinstance(value, Real) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if getattr(X, "ndim", 2) != 2 or (n_features := _num_features(X)) == 0:
            raise ValueError("X must be a 2D array with at least one feature")
        feature_names = _get_feature_names(X)
        usable = duration > 0
        if not usable.any() or (weights is not None and not weights[usable].any()):
            raise ValueError("Fitting requires at least one positive-exposure row with positive weight")
        with np.errstate(over="ignore"):
            rates = counts[usable] / duration[usable]
        if not np.isfinite(rates).all():
            raise ValueError("Observed rates exceed the range of finite floating-point values")

        context = X if usable.all() else _safe_indexing(X, np.flatnonzero(usable))
        if weights is not None:
            fit_params["sample_weight"] = weights[usable]
        fitted = clone(self.estimator).fit(context, rates, **fit_params)

        self.estimator_ = fitted
        self.dispersion_ = float(self.dispersion)
        self.min_rate_ = float(self.min_rate)
        self.n_features_in_ = n_features
        if feature_names is not None:
            self.feature_names_in_ = feature_names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def predict_rate(self, X: Any) -> np.ndarray:
        """Return expected counts per unit of exposure."""
        check_is_fitted(self, "estimator_")
        if getattr(X, "ndim", 2) != 2:
            raise ValueError("X must be a 2D array with at least one feature")
        validate_data(self, X, reset=False, skip_check_array=True)
        n_rows = _num_samples(X)
        if n_rows == 0:
            return np.empty(0)
        rate = _real_array(self.estimator_.predict(X), "predicted rate")
        if rate.shape == (n_rows, 1):
            rate = rate[:, 0]
        if rate.shape != (n_rows,) or not np.isfinite(rate).all():
            raise ValueError("The regressor must return one finite predicted rate per row")
        return np.maximum(rate, self.min_rate_)

    def predict(self, X: Any, *, exposure: float | Sequence[float] = 1.0) -> np.ndarray:
        """Return the expected count over the requested exposure."""
        duration = _exposure(exposure, _num_samples(X))
        with np.errstate(over="ignore"):
            mean = self.predict_rate(X) * duration
        if not np.isfinite(mean).all():
            raise ValueError("Expected counts exceed the range of finite floating-point values")
        return mean

    def predict_variance(self, X: Any, *, exposure: float | Sequence[float] = 1.0) -> np.ndarray:
        """Return the variance of the fitted count distribution."""
        mean = self.predict(X, exposure=exposure)
        with np.errstate(over="ignore"):
            variance = mean * (1 + self.dispersion_ * mean)
        if not np.isfinite(variance).all():
            raise ValueError("Count variance exceeds the range of finite floating-point values")
        return variance

    def _evaluate(self, method: str, points: np.ndarray, mean: np.ndarray) -> np.ndarray:
        poisson_method = getattr(poisson, method)
        if self.dispersion_ == 0:
            return poisson_method(points, mean)
        with np.errstate(over="ignore"):
            size = np.divide(1.0, self.dispersion_)
            inflation = self.dispersion_ * mean
        # Avoid losing precision when the negative binomial approaches Poisson.
        near_poisson = inflation < np.sqrt(np.finfo(float).eps)
        if not np.isfinite(size) or near_poisson.all():
            return poisson_method(points, mean)
        probability = 1 / (1 + inflation)
        if (probability == 0).any():
            raise ValueError("Dispersion and expected counts are too large for the negative binomial distribution")
        values = getattr(nbinom, method)(points, size, probability)
        if near_poisson.any():
            values = np.where(near_poisson, poisson_method(points, mean), values)
        return values

    def _upper_quantile(self, mean: np.ndarray, tail: float) -> np.ndarray:
        upper = self._evaluate("isf", np.asarray(tail), mean)
        missing = ~np.isfinite(upper)
        if not missing.any():
            return upper

        # Some SciPy inverses lose the upper tail when 1 - tail rounds to 1.
        local_mean = mean[missing]
        lo = np.full(len(local_mean), -1.0)
        hi = np.maximum(np.ceil(local_mean), 1)
        largest_integer = 2 ** 53
        while (grow := self._evaluate("sf", hi, local_mean) > tail).any():
            if (hi[grow] >= largest_integer).any():
                raise ValueError("Upper count quantile exceeds the range of exactly represented integers")
            hi[grow] = np.minimum(hi[grow] * 2, largest_integer)
        if (hi > largest_integer).any():
            raise ValueError("Upper count quantile exceeds the range of exactly represented integers")
        while (search := hi - lo > 1).any():
            middle = lo + np.floor((hi - lo) / 2)
            too_low = self._evaluate("sf", middle, local_mean) > tail
            lo[search & too_low] = middle[search & too_low]
            hi[search & ~too_low] = middle[search & ~too_low]
        upper[missing] = hi
        return upper

    def predict_pmf(self, X: Any, counts: Sequence[int] | int, *, exposure: Any = 1.0) -> np.ndarray:
        """Return the probability of each requested count for every row."""
        points = np.atleast_1d(_counts(counts, "counts"))
        if points.ndim != 1:
            raise ValueError("counts must be a scalar or a one-dimensional sequence")
        return self._evaluate("pmf", points[None, :], self.predict(X, exposure=exposure)[:, None])

    def predict_cdf(self, X: Any, counts: Sequence[int] | int, *, exposure: Any = 1.0) -> np.ndarray:
        """Return the probability of a count at or below each requested threshold."""
        points = np.atleast_1d(_real_array(counts, "counts"))
        if points.ndim != 1 or not np.isfinite(points).all():
            raise ValueError("counts must be a finite scalar or a one-dimensional sequence")
        return self._evaluate("cdf", points[None, :], self.predict(X, exposure=exposure)[:, None])

    def predict_quantiles(self, X: Any, levels: Sequence[float] | float, *, exposure: Any = 1.0) -> np.ndarray:
        """Return integer-valued quantiles ordered as the requested levels."""
        points = np.atleast_1d(_real_array(levels, "levels"))
        if points.ndim != 1 or not points.size or not np.all((points > 0) & (points < 1)):
            raise ValueError("levels must be a nonempty vector of probabilities in (0, 1)")
        return self._evaluate("ppf", points[None, :], self.predict(X, exposure=exposure)[:, None])

    def predict_interval(self, X: Any, *, coverage: float = 0.9, exposure: Any = 1.0) -> np.ndarray:
        """Return lower and upper equal-tail bounds for the predicted count."""
        if not isinstance(coverage, Real) or not 0 < coverage < 1:
            raise ValueError("coverage must be between 0 and 1")
        tail = (1 - coverage) / 2
        mean = self.predict(X, exposure=exposure)
        lower = self._evaluate("ppf", np.asarray(tail), mean)
        upper = self._upper_quantile(mean, tail)
        return np.column_stack([lower, upper])

    def calibrate_dispersion(
        self, X: Any, y: Any, *, exposure: float | Sequence[float] = 1.0, sample_weight: Any = None,
    ) -> CountRegressor:
        """Estimate NB2 dispersion by matching squared residuals on held-out data."""
        counts, duration = _observed(y, exposure, _num_samples(X))
        weights = _weights(sample_weight, len(counts))
        mean = self.predict(X, exposure=duration)
        selected = mean > 0 if weights is None else (mean > 0) & (weights > 0)
        means = mean[selected]
        if not (means > 0).any():
            raise ValueError("Dispersion calibration requires some positive expected counts")
        observed = counts[selected]
        scale = max(1.0, means.max(), observed.max())
        scaled_mean = means / scale
        excess = ((observed - means) / scale) ** 2 - scaled_mean / scale
        active_weights = None if weights is None else weights[selected] / weights[selected].max()
        numerator = np.average(excess, weights=active_weights)
        denominator = np.average(scaled_mean ** 2, weights=active_weights)
        if numerator <= 0:
            dispersion = 0.0
        elif denominator == 0 or not np.isfinite(dispersion := numerator / denominator):
            raise ValueError("Dispersion is not finite for the supplied calibration data")
        self.dispersion_ = float(dispersion)
        return self

    def score(self, X: Any, y: Any, sample_weight: Any = None, *, exposure: Any = 1.0) -> float:
        """Return the mean log probability of the observed counts."""
        counts, duration = _observed(y, exposure, _num_samples(X))
        weights = _weights(sample_weight, len(counts))
        log_probability = self._evaluate("logpmf", counts, self.predict(X, exposure=duration))
        if weights is None:
            return float(log_probability.mean())
        active = weights > 0
        return float(np.average(log_probability[active], weights=weights[active] / weights.max()))

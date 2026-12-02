"""Weighted split conformal regression under covariate shift."""

from typing import Literal

import numpy as np
from sklearn.exceptions import NotFittedError


class WeightedConformalRegressor:
    """Calibrate regression intervals using target-to-source density ratios.

    Fit the base estimator before calibration. Use independent, labeled
    calibration data from the source distribution. Provide weights proportional
    to the target-to-source input density ratio, on the same scale for both
    calibration and query rows. Coverage is marginal over the target domain
    under the known-ratio covariate-shift assumptions, which include a shared
    conditional target distribution and target support contained in source
    support. Estimated weights give an approximate correction.

    ``method="absolute"`` expands a scalar point prediction symmetrically.
    ``method="quantile"`` expands the existing equal-tailed interval of an
    estimator that supports Lattice's quantile prediction interface.
    """

    def __init__(self, regressor, *, coverage: float = 0.9, method: Literal["absolute", "quantile"] = "absolute"):
        self.regressor = regressor
        self.coverage = coverage
        self.method = method

    def calibrate(self, X, y, *, weights):
        """Store weighted calibration scores computed on held-out labels."""
        if not 0 < self.coverage < 1:
            raise ValueError("coverage must be strictly between zero and one")
        if self.method not in ("absolute", "quantile"):
            raise ValueError("method must be 'absolute' or 'quantile'")
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all():
            raise ValueError("y must provide a nonempty vector of finite calibration targets")
        weights = _weights(weights, len(y))
        positive = weights > 0
        if not np.any(positive):
            raise ValueError("at least one calibration weight must be positive")

        bounds = _bounds(self.regressor, X, self.method, self.coverage)
        if len(bounds) != len(y):
            raise ValueError("calibration features and targets must have matching rows")
        scores = np.maximum(0, np.maximum(bounds[positive, 0] - y[positive], y[positive] - bounds[positive, 1]))
        if not np.isfinite(scores).all():
            raise ValueError("calibration residuals must be finite")
        order = np.argsort(scores, kind="stable")
        scale = float(weights.max())

        self.calibration_scores_ = scores[order]
        self.cumulative_weights_ = np.cumsum(weights[positive][order] / scale)
        self.weight_scale_ = scale
        self.coverage_ = self.coverage
        self.method_ = self.method
        self._calibrated_regressor = self.regressor
        return self

    def predict(self, X) -> np.ndarray:
        """Return the base regressor's ordinary point predictions."""
        return self.regressor.predict(X)

    def predict_interval(self, X, *, weights) -> np.ndarray:
        """Expand predictions using a weighted quantile for each query row.

        The query weight contributes an atom at infinity. When the weighted
        rank falls on that atom, the returned interval is unbounded.
        """
        if not hasattr(self, "_calibrated_regressor") or self._calibrated_regressor is not self.regressor:
            raise NotFittedError("Calibrate the fitted regressor before predicting intervals")
        bounds = _bounds(self.regressor, X, self.method_, self.coverage_)
        weights = _weights(weights, len(bounds))
        cumulative = self.cumulative_weights_
        with np.errstate(over="ignore"):
            threshold = self.coverage_ * (cumulative[-1] + weights / self.weight_scale_)
        rank = np.searchsorted(cumulative, threshold, side="left")
        correction = np.full(len(bounds), np.inf)
        usable = rank < len(cumulative)
        correction[usable] = self.calibration_scores_[rank[usable]]
        return bounds + correction[:, None] * np.array([-1, 1])


def _weights(values, n_rows):
    weights = np.asarray(values, dtype=float)
    if weights.ndim == 0:
        weights = np.broadcast_to(weights, (n_rows,))
    if weights.shape != (n_rows,) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("weights must be finite and nonnegative, with one value per row or one common value")
    return weights


def _bounds(regressor, X, method, coverage):
    if method == "absolute":
        prediction = np.asarray(regressor.predict(X), dtype=float)
        if prediction.ndim != 1 or not np.isfinite(prediction).all():
            raise ValueError("the regressor must provide one finite point prediction per row")
        return np.column_stack((prediction, prediction))
    tail = (1 - coverage) / 2
    result = np.asarray(regressor.predict(X, output_type="quantiles", alphas=[tail, 1 - tail]), dtype=float)
    if (
        result.ndim != 2 or result.shape[1] != 2 or not np.isfinite(result).all()
        or np.any(result[:, 0] > result[:, 1])
    ):
        raise ValueError("the regressor must provide two finite, ordered quantiles per row")
    return result

"""Split conformal prediction intervals for a fitted Lattice regressor."""

import math

import numpy as np
from sklearn.exceptions import NotFittedError


class ConformalRegressor:
    """Calibrate regression quantiles with a separate labeled calibration set.

    Fit ``regressor`` on training rows first, then call ``calibrate`` with data
    excluded from model fitting. ``coverage`` is the target marginal coverage
    under exchangeability of calibration and future examples. Recalibrate
    whenever the underlying regressor is refit. Uncalibrated point predictions
    are available through the original regressor or this wrapper's ``predict``.
    """

    def __init__(self, regressor, *, coverage: float = 0.9):
        self.regressor = regressor
        self.coverage = coverage

    @staticmethod
    def _intervals(regressor, X, levels: list[float]) -> np.ndarray:
        values = np.asarray(
            regressor.predict(X, output_type="quantiles", alphas=levels),
            dtype=np.float64,
        )
        if values.ndim != 2 or values.shape[1] != 2:
            raise ValueError("The regressor must return two quantiles per sample.")
        if not np.isfinite(values).all() or np.any(values[:, 0] > values[:, 1]):
            raise ValueError("The regressor must return finite, ordered quantiles.")
        return values

    def calibrate(self, X, y):
        """Fit a nonnegative conformal correction on held-out rows."""
        coverage = float(self.coverage)
        if not 0 < coverage < 1:
            raise ValueError("coverage must be strictly between 0 and 1.")
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
            raise ValueError("Calibration targets must be a nonempty vector of finite values.")

        rank = math.ceil((y.size + 1) * coverage)
        if rank > y.size:
            raise ValueError("Too few calibration samples for the requested finite interval.")
        tail = (1 - coverage) / 2
        levels = [tail, 1 - tail]
        bounds = self._intervals(self.regressor, X, levels)
        if len(bounds) != y.size:
            raise ValueError("Calibration features and targets must have the same length.")

        scores = np.maximum(0, np.maximum(bounds[:, 0] - y, y - bounds[:, 1]))
        self.correction_ = float(np.partition(scores, rank - 1)[rank - 1])
        self.coverage_ = coverage
        self._levels = levels
        self._calibrated_regressor = self.regressor
        return self

    def predict(self, X) -> np.ndarray:
        """Return the fitted regressor's point predictions."""
        return self.regressor.predict(X)

    def predict_interval(self, X) -> np.ndarray:
        """Return calibrated lower and upper bounds in columns 0 and 1."""
        if not hasattr(self, "correction_") or self.regressor is not self._calibrated_regressor:
            raise NotFittedError("Calibrate the fitted regressor before predicting intervals.")
        bounds = self._intervals(self.regressor, X, self._levels)
        return bounds + np.array([-self.correction_, self.correction_])

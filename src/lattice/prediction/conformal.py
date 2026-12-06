"""Split conformal prediction intervals for a fitted Lattice regressor."""

import math
from typing import Optional

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import NotFittedError


class ConformalRegressor(RegressorMixin, BaseEstimator):
    """Calibrate regression quantiles with a separate labeled calibration set.

    Fit ``regressor`` on training rows first, then call ``calibrate`` with data
    excluded from model fitting. ``coverage`` is the target marginal coverage
    under exchangeability of calibration and future examples. The correction is
    nonnegative, so native intervals that already over-cover are widened instead
    of narrowed.

    Recalibrate whenever the underlying regressor is refit. ``fit`` resets the
    wrapper to an uncalibrated state, and a refit that replaces the wrapped
    model is detected. An in-place refit that keeps the same fitted model cannot
    be observed from the wrapper. Uncalibrated point predictions are available
    through the original regressor or this wrapper's ``predict``.

    Parameters
    ----------
    regressor : LatticeRegressor
        Fitted regressor returning two quantiles per sample for
        ``output_type="quantiles"``.

    coverage : float, default=0.9
        Target marginal coverage, strictly between 0 and 1.

    Attributes
    ----------
    correction_ : float
        Nonnegative conformal correction added to both native quantiles.
    scores_ : np.ndarray of shape (n_calibration,)
        Sorted nonconformity scores of the calibration rows.
    coverage_ : float
        Coverage the wrapper was calibrated for.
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

    @staticmethod
    def _validate_coverage(coverage: float) -> float:
        value = float(coverage)
        if not 0 < value < 1:
            raise ValueError("coverage must be strictly between 0 and 1.")
        return value

    @staticmethod
    def _correction(scores: np.ndarray, coverage: float) -> float:
        rank = math.ceil((scores.size + 1) * coverage)
        if rank > scores.size:
            raise ValueError("Too few calibration samples for the requested finite interval.")
        return float(scores[rank - 1])

    def _reset_calibration(self) -> None:
        for name in (
            "correction_",
            "scores_",
            "coverage_",
            "_levels",
            "_calibrated_regressor",
            "_calibrated_model",
        ):
            self.__dict__.pop(name, None)

    def _check_calibrated(self) -> None:
        if not hasattr(self, "correction_"):
            raise NotFittedError("Calibrate the fitted regressor before predicting intervals.")
        refit = self.regressor is not self._calibrated_regressor or getattr(
            self.regressor, "model_", None
        ) is not self._calibrated_model
        if refit:
            raise NotFittedError(
                "The wrapped regressor was refit after calibration; recalibrate before predicting intervals."
            )

    def fit(self, X, y):
        """Fit the wrapped regressor and drop any previous calibration.

        Calibrated intervals still require a separate ``calibrate`` call on rows
        the regressor was not fitted on.
        """
        self.regressor.fit(X, y)
        self._reset_calibration()
        return self

    def calibrate(self, X, y):
        """Fit a nonnegative conformal correction on held-out rows."""
        coverage = self._validate_coverage(self.coverage)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
            raise ValueError("Calibration targets must be a nonempty vector of finite values.")

        tail = (1 - coverage) / 2
        levels = [tail, 1 - tail]
        bounds = self._intervals(self.regressor, X, levels)
        if len(bounds) != y.size:
            raise ValueError("Calibration features and targets must have the same length.")

        scores = np.maximum(0, np.maximum(bounds[:, 0] - y, y - bounds[:, 1]))
        self.scores_ = np.sort(scores)
        self.correction_ = self._correction(self.scores_, coverage)
        self.coverage_ = coverage
        self._levels = levels
        self._calibrated_regressor = self.regressor
        self._calibrated_model = getattr(self.regressor, "model_", None)
        return self

    def predict(self, X) -> np.ndarray:
        """Return the fitted regressor's point predictions."""
        return self.regressor.predict(X)

    def predict_interval(self, X) -> np.ndarray:
        """Return calibrated lower and upper bounds in columns 0 and 1."""
        self._check_calibrated()
        bounds = self._intervals(self.regressor, X, self._levels)
        return bounds + np.array([-self.correction_, self.correction_])

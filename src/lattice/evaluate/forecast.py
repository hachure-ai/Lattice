"""Direct multi-step forecasting with a Lattice regression estimator."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeRegressor


def _positive_integer(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def _covariates(values, n_rows: int) -> np.ndarray:
    if values is None:
        return np.empty((n_rows, 0))
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != n_rows or np.isinf(array).any():
        raise ValueError("known_covariates must contain one numeric feature row per timestep.")
    return array


class LatticeForecaster(BaseEstimator):
    """Forecast one ordered series using lags and optional known covariates.

    Supply history from oldest to newest at regular intervals. Covariate row
    ``t`` describes the same timestamp as target ``y[t]`` and must be knowable
    before the forecast is issued. The next ``horizon`` rows are supplied at
    prediction time in the same column order. Forecasts at different horizons
    share the last observed lags, so forecasts are never fed back as history.
    The number of training rows grows with ``max_horizon`` and series length.
    """

    def __init__(self, *, lags=(1, 7, 14), max_horizon: int = 7, regressor=None):
        self.lags = lags
        self.max_horizon = max_horizon
        self.regressor = regressor

    def fit(self, y, *, known_covariates=None):
        """Build historical origin/horizon pairs and fit the tabular estimator."""
        lags = tuple(self.lags)
        if not lags or not all(map(_positive_integer, lags)) or len(set(lags)) != len(lags):
            raise ValueError("lags must contain unique positive integers.")
        if not _positive_integer(self.max_horizon):
            raise ValueError("max_horizon must be a positive integer.")
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or not np.isfinite(y).all():
            raise ValueError("y must be a one-dimensional series of finite values.")
        max_lag = max(lags)
        if y.size < max_lag + self.max_horizon:
            raise ValueError("History must contain at least max(lags) + max_horizon observations.")
        covariates = _covariates(known_covariates, y.size)

        rows, targets = [], []
        for step in range(1, self.max_horizon + 1):
            origins = np.arange(max_lag, y.size - step + 1)
            target_positions = origins + step - 1
            rows.append(np.column_stack((
                y[origins[:, None] - lags],
                np.full(origins.size, step),
                covariates[target_positions],
            )))
            targets.append(y[target_positions])

        estimator = LatticeRegressor() if self.regressor is None else clone(self.regressor)
        estimator.fit(np.concatenate(rows), np.concatenate(targets))
        self.regressor_ = estimator
        self.lag_values_ = y[y.size - np.asarray(lags)]
        self.n_covariates_ = covariates.shape[1]
        self.max_horizon_ = self.max_horizon
        return self

    def predict(self, horizon: int, *, known_covariates=None, quantiles=None) -> np.ndarray:
        """Return one point forecast per step, or a matrix of requested quantiles."""
        check_is_fitted(self, "regressor_")
        if not _positive_integer(horizon) or horizon > self.max_horizon_:
            raise ValueError("horizon must be between 1 and the fitted max_horizon.")
        covariates = _covariates(known_covariates, horizon)
        if covariates.shape[1] != self.n_covariates_:
            raise ValueError("Future covariates must match the number of fitted covariate columns.")
        rows = np.column_stack((
            np.tile(self.lag_values_, (horizon, 1)), np.arange(1, horizon + 1), covariates
        ))
        if quantiles is None:
            return self.regressor_.predict(rows)
        levels = np.asarray(quantiles, dtype=np.float64)
        if levels.ndim != 1 or levels.size == 0 or not ((0 < levels) & (levels < 1)).all():
            raise ValueError("quantiles must contain values strictly between 0 and 1.")
        return self.regressor_.predict(rows, output_type="quantiles", alphas=levels.tolist())

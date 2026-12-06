"""Rolling-origin evaluation for multi-step forecasts."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone


@dataclass(frozen=True)
class RollingBacktest:
    """Forecasts and observed targets indexed by origin and horizon."""

    origins: np.ndarray
    train_starts: np.ndarray
    horizons: np.ndarray
    forecasts: np.ndarray
    actuals: np.ndarray

    @property
    def target_indices(self) -> np.ndarray:
        """Zero-based target positions for each origin and horizon."""
        return self.origins[:, None] + self.horizons

    @property
    def errors(self) -> np.ndarray:
        """Signed prediction errors. Positive values indicate overprediction."""
        return self.forecasts - self.actuals

    @property
    def mae_by_horizon(self) -> np.ndarray:
        return np.abs(self.errors).mean(axis=0)

    @property
    def rmse_by_horizon(self) -> np.ndarray:
        return np.sqrt(np.square(self.errors).mean(axis=0))

    @property
    def bias_by_horizon(self) -> np.ndarray:
        return self.errors.mean(axis=0)


def rolling_origin_backtest(
    forecaster,
    y,
    *,
    initial_window: int,
    horizon: int,
    step: int = 1,
    window: int | None = None,
    gap: int = 0,
    known_covariates=None,
) -> RollingBacktest:
    """Score multi-step forecasts with chronological training windows.

    Supply a finite time series from oldest to newest at regular intervals.
    ``initial_window`` is the number of observations available at the first
    origin. A ``window`` caps the number of observations used for each fit.
    With no cap, each fit starts at the beginning of the series. Origins are
    separated by ``step`` observations, and only complete forecast windows
    are evaluated.

    A fresh clone calls ``fit(y_train)`` and then ``predict(gap + horizon)`` at
    each origin. The first ``gap`` predictions are excluded from scoring.
    When provided, ``known_covariates`` is a table with one row per timestep.
    Covariates must be available when the forecast is made. The corresponding
    training and future slices are passed as ``known_covariates`` to ``fit``
    and ``predict``, including any gap rows in the future slice.
    """
    counts = [
        (initial_window, "initial_window", 1),
        (horizon, "horizon", 1),
        (step, "step", 1),
        (gap, "gap", 0),
    ]
    if window is not None:
        counts.append((window, "window", 1))
    for value, name, minimum in counts:
        if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer at least {minimum}")

    series = np.asarray(y, dtype=float)
    if series.ndim != 1 or not np.isfinite(series).all():
        raise ValueError("y must be a one-dimensional series of finite values")
    total_horizon = horizon + gap
    if len(series) < initial_window + total_horizon:
        raise ValueError("The series is too short for a complete backtest window")

    covariates = None
    if known_covariates is not None:
        covariates = (
            known_covariates if hasattr(known_covariates, "iloc") else np.asarray(known_covariates)
        )
        if covariates.ndim != 2 or len(covariates) != len(series):
            raise ValueError("known_covariates must contain a table with one row per timestep")

    origins = np.arange(initial_window - 1, len(series) - total_horizon, step)
    train_starts = np.zeros_like(origins) if window is None else np.maximum(0, origins + 1 - window)
    horizons = np.arange(gap + 1, total_horizon + 1)
    forecasts = np.empty((len(origins), horizon))
    for row, (start, origin) in enumerate(zip(train_starts, origins)):
        history = slice(start, origin + 1)
        future = slice(origin + 1, origin + 1 + total_horizon)
        fit_kwargs, predict_kwargs = {}, {}
        if covariates is not None:
            fit_kwargs["known_covariates"] = _window(covariates, history)
            predict_kwargs["known_covariates"] = _window(covariates, future)
        fitted = clone(forecaster).fit(series[history].copy(), **fit_kwargs)
        prediction = np.asarray(fitted.predict(total_horizon, **predict_kwargs), dtype=float)
        if prediction.shape != (total_horizon,) or not np.isfinite(prediction).all():
            raise ValueError("the forecaster must return one finite point prediction per step")
        forecasts[row] = prediction[gap:]

    actuals = series[origins[:, None] + horizons]
    return RollingBacktest(origins, train_starts, horizons, forecasts, actuals)


def _window(values, selection):
    result = values.iloc[selection] if hasattr(values, "iloc") else values[selection]
    return result.copy()

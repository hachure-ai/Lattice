"""Discrete-time survival prediction with right-censored observations."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from operator import index
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils import _safe_indexing
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from .._sklearn.sklearn_utils import _get_feature_names, _num_features, _num_samples, validate_data

__all__ = ["DiscreteTimeSurvival"]


def _survival_targets(y: Any, event: Any = None) -> tuple[np.ndarray, np.ndarray]:
    if event is None:
        columns = getattr(y, "columns", ())
        if {"time", "event"}.issubset(columns):
            event, y = y["event"], y["time"]
        else:
            structured = np.asarray(y)
            fields = structured.dtype.names
            if fields is None or len(fields) != 2:
                raise ValueError("Supply times and event indicators, or a structured array with event and time fields")
            event, y = structured[fields[0]], structured[fields[1]]

    if np.iscomplexobj(y):
        raise ValueError("Observed times must be real-valued")
    times = np.asarray(y, dtype=float)
    events = np.asarray(event)
    if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times) & (times > 0)):
        raise ValueError("Observed times must be a nonempty vector of strictly positive finite values")
    try:
        valid_events = events.ndim == 1 and events.dtype.kind in "biufO" and np.isin(events, (0, 1)).all()
    except (TypeError, ValueError):
        valid_events = False
    if not valid_events:
        raise ValueError("Event indicators must be a vector of boolean or 0/1 values")
    check_consistent_length(times, events)
    return times, events.astype(bool)


def _interval_target(
    times: np.ndarray, events: np.ndarray, start: float, end: float,
) -> tuple[np.ndarray, np.ndarray]:
    at_risk = times > start
    failed = at_risk & events & (times <= end)
    observed = failed | (at_risk & (times >= end))
    return observed, failed


def _weights(sample_weight: Any, n_rows: int) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n_rows)
    if np.iscomplexobj(sample_weight):
        raise ValueError("sample_weight must contain real values")
    weights = np.asarray(sample_weight, dtype=float)
    if weights.shape != (n_rows,) or not np.isfinite(weights).all() or (weights < 0).any() or not weights.any():
        raise ValueError("sample_weight must contain one finite nonnegative weight per row and some positive weight")
    return weights


class DiscreteTimeSurvival(BaseEstimator):
    """Predict conditional hazards and survival curves with a binary classifier.

    ``estimator`` is a cloneable probabilistic binary classifier such as
    ``LatticeClassifier``. It fits one copy per interval with both observed
    outcomes. Intervals where all observed outcomes agree use that constant.

    ``time_grid`` sets strictly increasing positive interval endpoints within
    the range of observed follow-up. By default, up to ``n_time_bins`` endpoints
    are chosen from quantiles of the observed times. Intervals start at time
    zero and include their upper endpoint. A record censored partway through an
    interval contributes only to earlier intervals that it completed.

    After fit, ``time_grid_`` gives the endpoints and ``n_observed_`` and
    ``n_events_`` record the number of observations and events in each interval.
    Curves are right-continuous step functions defined through the last endpoint.
    The model assumes that censoring is independent of failure conditional on
    the input features.
    """

    def __init__(
        self, estimator: Any, *, time_grid: Sequence[float] | None = None, n_time_bins: int = 10,
    ):
        self.estimator = estimator
        self.time_grid = time_grid
        self.n_time_bins = n_time_bins

    def _grid(self, times: np.ndarray) -> np.ndarray:
        if self.time_grid is None:
            n_bins = index(self.n_time_bins)
            if n_bins < 1:
                raise ValueError("n_time_bins must be a positive integer")
            if n_bins >= len(times):
                return np.unique(times)
            ranks = (np.arange(1, n_bins + 1) * len(times) - 1) // n_bins
            return np.unique(np.partition(times, ranks)[ranks])
        if np.iscomplexobj(self.time_grid):
            raise ValueError("time_grid must contain real values")
        grid = np.array(self.time_grid, dtype=float, copy=True)
        if grid.ndim != 1 or not len(grid) or not np.all(np.isfinite(grid) & (grid > 0)) or (np.diff(grid) <= 0).any():
            raise ValueError("time_grid must be a nonempty vector of strictly increasing positive finite endpoints")
        if grid[-1] > times.max():
            raise ValueError("time_grid cannot extend beyond the largest observed follow-up time")
        return grid

    def fit(
        self, X: Any, y: Any, event: Any = None, *, sample_weight: Any = None, **fit_params: Any,
    ) -> DiscreteTimeSurvival:
        """Fit on observed times with ``event=1`` for events and ``0`` for censoring.

        With ``event=None``, supply a DataFrame with ``time`` and ``event``
        columns or a structured array whose first field is the event indicator
        and second field is the observed time. Supply ``sample_weight`` when
        the underlying estimator accepts it. Other fit parameters are forwarded
        unchanged to each fitted classifier.
        """
        times, events = _survival_targets(y, event)
        check_consistent_length(X, times)
        if getattr(X, "ndim", 2) != 2 or (n_features := _num_features(X)) == 0:
            raise ValueError("X must be a 2D array with at least one feature")
        feature_names = _get_feature_names(X)
        weights = _weights(sample_weight, len(times))
        grid = self._grid(times[weights > 0])
        if not callable(getattr(self.estimator, "predict_proba", None)):
            raise TypeError("estimator must implement predict_proba()")

        estimators, constants, positive_indices, counts, event_counts = [], [], [], [], []
        for start, end in zip(np.r_[0.0, grid[:-1]], grid):
            observed, failed = _interval_target(times, events, start, end)
            selected = np.flatnonzero(observed & (weights > 0))
            binary = failed[selected].astype(np.int8)
            n_events = int(binary.sum())
            counts.append(len(binary))
            event_counts.append(n_events)
            if n_events == 0 or n_events == len(binary):
                estimators.append(None)
                constants.append(float(n_events > 0))
                positive_indices.append(None)
                continue

            kwargs = fit_params if sample_weight is None else dict(fit_params, sample_weight=weights[selected])
            fitted = clone(self.estimator).fit(_safe_indexing(X, selected), binary, **kwargs)
            classes = tuple(getattr(fitted, "classes_", ()))
            if classes not in ((0, 1), (1, 0)):
                raise ValueError("Each fitted binary estimator must have classes_ containing 0 and 1")
            estimators.append(fitted)
            constants.append(None)
            positive_indices.append(classes.index(1))

        self.time_grid_ = grid
        self.estimators_ = tuple(estimators)
        self._constants_ = tuple(constants)
        self._positive_indices_ = tuple(positive_indices)
        self.n_observed_ = np.array(counts)
        self.n_events_ = np.array(event_counts)
        self.n_features_in_ = n_features
        if feature_names is not None:
            self.feature_names_in_ = feature_names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def predict_hazard(self, X: Any) -> np.ndarray:
        """Return event probabilities in each interval conditional on reaching it."""
        check_is_fitted(self, "estimators_")
        return self._predict_hazard(X, len(self.time_grid_))

    def _predict_hazard(self, X: Any, n_intervals: int) -> np.ndarray:
        if getattr(X, "ndim", 2) != 2:
            raise ValueError("X must be a 2D array with at least one feature")
        validate_data(self, X, reset=False, skip_check_array=True)
        n_rows = _num_samples(X)
        hazard = np.empty((n_rows, n_intervals))
        if not n_rows:
            return hazard
        for i, estimator in enumerate(self.estimators_[:n_intervals]):
            if estimator is None:
                hazard[:, i] = self._constants_[i]
                continue
            binary = np.asarray(estimator.predict_proba(X), dtype=float)
            if binary.shape != (n_rows, 2):
                raise ValueError("Each binary predict_proba() must return two columns with one row per sample")
            hazard[:, i] = binary[:, self._positive_indices_[i]]
        if not np.all((hazard >= 0) & (hazard <= 1)):
            raise ValueError("Each interval classifier must return finite probabilities between 0 and 1")
        return hazard

    def predict_survival(self, X: Any, times: Sequence[float] | float | None = None) -> np.ndarray:
        """Return survival probabilities at the requested times or all fitted endpoints."""
        check_is_fitted(self, "estimators_")
        if times is None:
            return np.cumprod(1 - self._predict_hazard(X, len(self.time_grid_)), axis=1)
        if np.iscomplexobj(times):
            raise ValueError("Prediction times must be real-valued")
        query = np.atleast_1d(np.asarray(times, dtype=float))
        if query.ndim != 1 or not np.all((query >= 0) & (query <= self.time_grid_[-1])):
            raise ValueError("Prediction times must be values within the fitted follow-up horizon")
        positions = np.searchsorted(self.time_grid_, query, side="right")
        hazard = self._predict_hazard(X, positions.max(initial=0))
        survival = np.cumprod(1 - hazard, axis=1)
        with_baseline = np.column_stack([np.ones(len(survival)), survival])
        return with_baseline[:, positions]

    def predict_event_probability(self, X: Any, times: Sequence[float] | float | None = None) -> np.ndarray:
        """Return cumulative probabilities of an event by the requested times."""
        return 1 - self.predict_survival(X, times)

    def predict(self, X: Any) -> np.ndarray:
        """Return cumulative event risk at the last fitted endpoint."""
        return self.predict_event_probability(X)[:, -1]

    def predict_quantile(self, X: Any, q: float = 0.5) -> np.ndarray:
        """Return the first endpoint with risk at least q, or inf if unreached."""
        if not isinstance(q, Real) or not 0 < q <= 1:
            raise ValueError("q must be a number in (0, 1]")
        reached = self.predict_event_probability(X) >= q
        return np.r_[self.time_grid_, np.inf][(~reached).sum(axis=1)]

    def score(self, X: Any, y: Any, event: Any = None, *, sample_weight: Any = None) -> float:
        """Return mean held-out log likelihood on the fitted interval grid.

        Event probabilities are clipped away from zero for numerical stability.
        Compare likelihoods across estimators evaluated on the same endpoints.
        """
        check_is_fitted(self, "estimators_")
        times, events = _survival_targets(y, event)
        check_consistent_length(X, times)
        weights = _weights(sample_weight, len(times))
        hazards = self.predict_hazard(X)
        log_likelihood = np.zeros(len(times))
        minimum = np.finfo(float).eps
        for i, (start, end) in enumerate(zip(np.r_[0.0, self.time_grid_[:-1]], self.time_grid_)):
            observed, failed = _interval_target(times, events, start, end)
            probability = np.where(failed[observed], hazards[observed, i], 1 - hazards[observed, i])
            log_likelihood[observed] += np.log(np.maximum(probability, minimum))
        return float(np.average(log_likelihood, weights=weights))

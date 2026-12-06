"""Conditional outlier scoring for numeric tables."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeRegressor


class ConditionalAnomalyDetector(BaseEstimator):
    """Score how unusual each numeric feature is given the other features.

    Fit on typical rows. Each selected feature gets a separate regressor
    trained on its observed entries. Per-cell scores are distances from the
    predicted median, scaled by the relevant side of its quantile interval.
    A row's anomaly score is the largest observed per-cell score. Missing
    cells in the selected features are skipped, and rows with none available
    receive NaN. Use separate typical rows to calibrate a binary cutoff.
    """

    def __init__(self, regressor=None, *, features=None):
        self.regressor = regressor
        self.features = features

    @staticmethod
    def _table(X):
        table = np.asarray(X, dtype=np.float64)
        if table.ndim != 2 or min(table.shape) == 0 or np.isinf(table).any():
            raise ValueError("X must be a nonempty numeric table without infinite values.")
        return table

    def fit(self, X, y=None):
        """Fit conditional models from the observed cells in X."""
        table = self._table(X)
        selected = tuple(range(table.shape[1])) if self.features is None else tuple(self.features)
        if not selected or any(
            isinstance(index, bool) or not isinstance(index, Integral)
            or not 0 <= index < table.shape[1] for index in selected
        ) or len(set(selected)) != len(selected):
            raise ValueError("features must contain unique, valid column indices.")

        models, constants, floors = {}, {}, {}
        for column in selected:
            observed = ~np.isnan(table[:, column])
            targets = table[observed, column]
            if targets.size == 0:
                raise ValueError(f"Feature {column} has no observed training values.")
            floors[column] = np.sqrt(np.finfo(np.float64).eps) * max(1.0, np.abs(targets).max())
            if table.shape[1] == 1 or np.all(targets == targets[0]):
                constants[column] = np.quantile(targets, [0.1, 0.5, 0.9])
            else:
                model = LatticeRegressor() if self.regressor is None else clone(self.regressor)
                model.fit(np.delete(table[observed], column, axis=1), targets)
                models[column] = model

        self.features_ = selected
        self.n_features_in_ = table.shape[1]
        self.models_ = models
        self.constants_ = constants
        self.scale_floors_ = floors
        self.__dict__.pop("offset_", None)
        return self

    def feature_scores(self, X) -> np.ndarray:
        """Return nonnegative cell scores in the order of ``features_``."""
        check_is_fitted(self, "features_")
        table = self._table(X)
        if table.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same feature count as the fitted table.")
        scores = np.full((len(table), len(self.features_)), np.nan)
        for index, column in enumerate(self.features_):
            observed = ~np.isnan(table[:, column])
            if not observed.any():
                continue
            values = table[observed, column]
            if column in self.models_:
                neighbors = np.delete(table[observed], column, axis=1)
                quantiles = np.asarray(self.models_[column].predict(
                    neighbors, output_type="quantiles", alphas=[0.1, 0.5, 0.9]
                ))
                if (
                    quantiles.shape != (values.size, 3) or not np.isfinite(quantiles).all()
                    or np.any(np.diff(quantiles, axis=1) < 0)
                ):
                    raise ValueError("The regressor must return three finite, ordered quantiles per row.")
                lower, median, upper = quantiles.T
            else:
                lower, median, upper = self.constants_[column]

            distance = values - median
            spread = np.where(distance < 0, median - lower, upper - median)
            scores[observed, index] = np.abs(distance) / np.maximum(spread, self.scale_floors_[column])
        return scores

    def score_samples(self, X) -> np.ndarray:
        """Return row scores, with higher values indicating more typical rows."""
        cells = self.feature_scores(X)
        worst = np.max(np.where(np.isnan(cells), -np.inf, cells), axis=1)
        return np.where(worst == -np.inf, np.nan, -worst)

    def calibrate(self, X, *, contamination: float = 0.05):
        """Set a cutoff from the lower score tail of held-out typical rows."""
        contamination = float(contamination)
        if not 0 < contamination < 1:
            raise ValueError("contamination must be strictly between 0 and 1.")
        scores = self.score_samples(X)
        scores = scores[np.isfinite(scores)]
        if scores.size == 0:
            raise ValueError("At least one calibration row must have a finite score.")
        self.offset_ = float(np.quantile(scores, contamination, method="lower"))
        return self

    def predict(self, X) -> np.ndarray:
        """Return -1 for outliers, 1 for inliers, and 0 for unscorable rows."""
        check_is_fitted(self, "offset_")
        scores = self.score_samples(X)
        return np.where(np.isnan(scores), 0, np.where(scores < self.offset_, -1, 1))

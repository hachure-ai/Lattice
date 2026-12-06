"""CV+ prediction intervals from cross-validated regression residuals."""

from math import floor
from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted

from .. import LatticeRegressor
from .._sklearn.sklearn_utils import validate_data


class CVPlusRegressor(RegressorMixin, BaseEstimator):
    """Fit a regression ensemble and calibrate intervals with all labeled rows.

    Each observation contributes one absolute prediction error, computed by a
    model that was fit on the other folds. Interval candidates pair that error
    with the same fold model's prediction on a new row. By default the base
    estimator is a LatticeRegressor. Use exchangeable observations for the CV+
    construction. Smaller ``n_splits`` saves fitting and serving resources.
    """

    def __init__(self, estimator=None, *, n_splits: int = 5, random_state=42):
        self.estimator = estimator
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        """Fit the fold regressors and record held-out residuals."""
        X = _table(X)
        y = np.asarray(y, dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError("y must contain one finite regression target per row")
        if (
            not isinstance(self.n_splits, Integral) or isinstance(self.n_splits, bool)
            or not 2 <= self.n_splits <= len(X)
        ):
            raise ValueError("n_splits must be at least 2 and at most the number of rows")

        folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        estimator = LatticeRegressor() if self.estimator is None else self.estimator
        fold_ids = np.empty(len(y), dtype=np.intp)
        residuals = np.empty(len(y))
        models = []
        for number, (train, held_out) in enumerate(folds.split(X)):
            model = clone(estimator).fit(_rows(X, train), y[train])
            prediction = _point_predictions(model, _rows(X, held_out))
            residuals[held_out] = np.abs(y[held_out] - prediction)
            fold_ids[held_out] = number
            models.append(model)
        if not np.isfinite(residuals).all():
            raise ValueError("Held-out residuals must be finite")

        validate_data(self, X, reset=True, skip_check_array=True)
        self.fold_models_ = tuple(models)
        self.fold_ids_ = fold_ids
        self.residuals_ = residuals
        return self

    def predict(self, X) -> np.ndarray:
        """Return the mean of the fitted fold models' point predictions."""
        X = self._check_query(X)
        if len(X) == 0:
            return np.empty(0)
        return self._fold_predictions(X).mean(axis=1)

    def predict_interval(self, X, *, alpha: float = 0.1, batch_size: int = 128) -> np.ndarray:
        """Return lower and upper CV+ bounds, using finite-sample tail ranks.

        If the requested rank lies outside the fitted sample, return an
        unbounded interval. ``batch_size`` limits how many query rows share an
        interval-candidate workspace and does not change the rank calculation.
        """
        X = self._check_query(X)
        if not 0 < alpha < 0.5:
            raise ValueError("alpha must be strictly between zero and one half")
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        n = len(self.residuals_)
        lower_rank = floor((n + 1) * alpha)
        if lower_rank == 0:
            return np.tile([-np.inf, np.inf], (len(X), 1))
        upper_rank = n + 1 - lower_rank
        result = np.empty((len(X), 2))
        for start in range(0, len(X), batch_size):
            stop = min(start + batch_size, len(X))
            fold_predictions = self._fold_predictions(_rows(X, slice(start, stop)))
            centers = fold_predictions[:, self.fold_ids_]
            candidates = centers - self.residuals_
            candidates.partition(lower_rank - 1, axis=1)
            result[start:stop, 0] = candidates[:, lower_rank - 1]
            candidates = centers + self.residuals_
            candidates.partition(upper_rank - 1, axis=1)
            result[start:stop, 1] = candidates[:, upper_rank - 1]
        return result

    def _check_query(self, X):
        check_is_fitted(self, "fold_models_")
        return validate_data(self, _table(X), reset=False, skip_check_array=True)

    def _fold_predictions(self, X):
        return np.column_stack([_point_predictions(model, X) for model in self.fold_models_])


def _table(X):
    result = X if hasattr(X, "iloc") else np.asarray(X)
    if result.ndim != 2 or result.shape[1] == 0:
        raise ValueError("X must be a two-dimensional table with at least one feature")
    return result


def _rows(X, index):
    return X.iloc[index] if hasattr(X, "iloc") else X[index]


def _point_predictions(model, X):
    predictions = np.asarray(model.predict(X), dtype=float)
    if predictions.shape != (len(X),) or not np.isfinite(predictions).all():
        raise ValueError("the estimator must return one finite point prediction per row")
    return predictions

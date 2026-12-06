"""Update labeled context while retaining a bounded recent window."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeClassifier, LatticeRegressor


@dataclass(frozen=True)
class _Window:
    X: object
    y: np.ndarray
    estimator: object
    classes: np.ndarray | None


def _is_frame(X) -> bool:
    return hasattr(X, "columns") and hasattr(X, "iloc")


class _RollingContext(BaseEstimator):
    def __init__(self, estimator=None, *, window_size: int = 512):
        self.estimator = estimator
        self.window_size = window_size

    @staticmethod
    def _table(X):
        table = X if _is_frame(X) else np.asarray(X)
        if table.ndim != 2 or min(table.shape) == 0:
            raise ValueError("X must be a nonempty two-dimensional table.")
        return table

    @staticmethod
    def _check_schema(previous, incoming):
        if previous.shape[1] != incoming.shape[1] or _is_frame(previous) != _is_frame(incoming):
            raise ValueError("Input must match the fitted context's feature count and container type.")
        if _is_frame(previous) and not previous.columns.equals(incoming.columns):
            raise ValueError("DataFrame columns must match the fitted context in order.")

    def _targets(self, X, y):
        targets = np.asarray(y, dtype=None if self._classification else np.float64)
        if targets.shape != (len(X),):
            raise ValueError("Supply one target per context row.")
        if not self._classification and not np.isfinite(targets).all():
            raise ValueError("Regression targets must be finite.")
        return targets

    def _replace(self, X, y, classes):
        if isinstance(self.window_size, bool) or not isinstance(self.window_size, Integral) or self.window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        size = self.window_size
        context = X.iloc[-size:].copy() if _is_frame(X) else X[-size:].copy()
        targets = y[-size:].copy()
        if classes is not None and not np.isin(y, classes).all():
            raise ValueError("New labels must be among the fitted classes.")

        estimator = None
        if classes is None or np.any(targets != targets[0]):
            estimator = self._default_estimator() if self.estimator is None else clone(self.estimator)
            estimator.fit(context, targets)
        self._state_ = _Window(context, targets, estimator, classes)
        return self

    def update(self, X, y):
        """Append labeled rows, then refit on the most recent context window.

        The previous window remains available if the new fit raises an error.
        Callers should serialize fit and update operations.
        """
        check_is_fitted(self, "_state_")
        previous = self._state_
        incoming = self._table(X)
        targets = self._targets(incoming, y)
        self._check_schema(previous.X, incoming)
        if _is_frame(previous.X):
            import pandas as pd

            rows = pd.concat((previous.X, incoming))
            for column, dtype in previous.X.dtypes.items():
                if isinstance(dtype, pd.CategoricalDtype):
                    rows[column] = rows[column].astype("category")
        else:
            rows = np.concatenate((previous.X, incoming))
        return self._replace(rows, np.concatenate((previous.y, targets)), previous.classes)

    @property
    def context_size_(self):
        return len(self._state_.y)

    @property
    def n_features_in_(self):
        return self._state_.X.shape[1]

    def _prediction_input(self, X):
        check_is_fitted(self, "_state_")
        state = self._state_
        incoming = self._table(X)
        self._check_schema(state.X, incoming)
        return state, incoming


class RollingContextRegressor(RegressorMixin, _RollingContext):
    """Refit a Lattice regressor on the most recent labeled rows."""

    _classification = False
    _default_estimator = LatticeRegressor

    def fit(self, X, y):
        table = self._table(X)
        return self._replace(table, self._targets(table, y), None)

    def predict(self, X, **kwargs):
        state, incoming = self._prediction_input(X)
        return state.estimator.predict(incoming, **kwargs)


class RollingContextClassifier(ClassifierMixin, _RollingContext):
    """Refit on recent rows while retaining a fixed class order across updates."""

    _classification = True
    _default_estimator = LatticeClassifier

    def fit(self, X, y, *, classes=None):
        table = self._table(X)
        targets = self._targets(table, y)
        classes = unique_labels(targets) if classes is None else unique_labels(classes)
        return self._replace(table, targets, classes)

    @property
    def classes_(self):
        return self._state_.classes.copy()

    def predict(self, X):
        state, incoming = self._prediction_input(X)
        if state.estimator is None:
            return np.repeat(state.y[0], len(incoming))
        return state.estimator.predict(incoming)

    def predict_proba(self, X):
        state, incoming = self._prediction_input(X)
        probabilities = np.zeros((len(incoming), len(state.classes)))
        if state.estimator is None:
            probabilities[:, np.searchsorted(state.classes, state.y[0])] = 1
        else:
            columns = np.searchsorted(state.classes, state.estimator.classes_)
            probabilities[:, columns] = state.estimator.predict_proba(incoming)
        return probabilities

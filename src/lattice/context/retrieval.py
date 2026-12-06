"""Nearest-neighbor context selection for numeric tables."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeClassifier, LatticeRegressor


class _LocalContextEstimator(BaseEstimator):
    def __init__(self, estimator=None, *, n_neighbors: int = 128):
        self.estimator = estimator
        self.n_neighbors = n_neighbors

    @staticmethod
    def _numeric_table(X):
        table = np.asarray(X, dtype=np.float64)
        if table.ndim != 2 or min(table.shape) == 0 or np.isinf(table).any():
            raise ValueError("X must be a nonempty numeric matrix without infinite values.")
        return table

    def fit(self, X, y):
        """Prepare the training-only scale and nearest-neighbor index."""
        if (
            isinstance(self.n_neighbors, bool) or not isinstance(self.n_neighbors, Integral)
            or self.n_neighbors < 1
        ):
            raise ValueError("n_neighbors must be a positive integer.")
        table = self._numeric_table(X)
        targets = np.asarray(y)
        if targets.shape != (table.shape[0],):
            raise ValueError("y must contain one target per context row.")

        transform = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler())
        neighbors = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(table)))
        neighbors.fit(transform.fit_transform(table))
        self.transform_ = transform
        self.neighbors_ = neighbors
        self.X_context_ = table.copy()
        self.y_context_ = targets.copy()
        self.n_features_in_ = table.shape[1]
        return self

    def _query_groups(self, X):
        check_is_fitted(self, "neighbors_")
        queries = self._numeric_table(X)
        if queries.shape[1] != self.n_features_in_:
            raise ValueError("Query feature count must match the fitted context.")
        neighbors = self.neighbors_.kneighbors(self.transform_.transform(queries), return_distance=False)
        groups = {}
        for row, context in enumerate(np.sort(neighbors, axis=1)):
            groups.setdefault(tuple(context), []).append(row)
        return queries, groups


class LocalContextRegressor(RegressorMixin, _LocalContextEstimator):
    """Regress with a nearby labeled subset for each query.

    Neighbor distance uses scaled numeric features, with missing values filled
    for distance computation only. The underlying regressor sees the original
    feature values. Queries that select the same rows share one estimator fit.
    Expect additional overhead when most queries select distinct contexts.
    """

    def fit(self, X, y):
        targets = np.asarray(y, dtype=np.float64)
        if not np.isfinite(targets).all():
            raise ValueError("Regression targets must be finite.")
        return super().fit(X, targets)

    def predict(self, X):
        queries, groups = self._query_groups(X)
        estimator = LatticeRegressor() if self.estimator is None else clone(self.estimator)
        predictions = np.empty(len(queries))
        for context, rows in groups.items():
            indices = list(context)
            targets = self.y_context_[indices]
            if np.all(targets == targets[0]):
                predictions[rows] = targets[0]
            else:
                estimator.fit(self.X_context_[indices], targets)
                predictions[rows] = estimator.predict(queries[rows])
        return predictions


class LocalContextClassifier(ClassifierMixin, _LocalContextEstimator):
    """Classify from nearby labeled rows, aligning scores to global classes.

    The same numeric retrieval rules as ``LocalContextRegressor`` apply.
    A class absent from a query's context receives probability zero. A context
    with only one class predicts that class with probability one.
    """

    def fit(self, X, y):
        classes = unique_labels(y)
        super().fit(X, y)
        self.classes_ = classes
        return self

    def predict_proba(self, X):
        queries, groups = self._query_groups(X)
        estimator = LatticeClassifier() if self.estimator is None else clone(self.estimator)
        predictions = np.zeros((len(queries), len(self.classes_)))
        for context, rows in groups.items():
            indices = list(context)
            targets = self.y_context_[indices]
            if np.all(targets == targets[0]):
                predictions[rows, np.searchsorted(self.classes_, targets[0])] = 1.0
            else:
                estimator.fit(self.X_context_[indices], targets)
                columns = np.searchsorted(self.classes_, estimator.classes_)
                predictions[np.ix_(rows, columns)] = estimator.predict_proba(queries[rows])
        return predictions

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

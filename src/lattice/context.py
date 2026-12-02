"""Fixed-size context selection for tabular inference."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from lattice import LatticeClassifier, LatticeRegressor


def select_context_indices(y, *, max_rows: int, stratify: bool = False, random_state=42) -> np.ndarray:
    """Return sorted context row indices, sampled without replacement.

    Stratification reserves at least one row per class, then distributes the
    remaining budget in proportion to the remaining rows of each class.
    When the budget covers the training table, return all rows in order.
    """
    if isinstance(max_rows, bool) or not isinstance(max_rows, Integral) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer.")
    y = np.asarray(y)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y must be a nonempty vector of targets.")
    if max_rows >= y.size:
        return np.arange(y.size)

    rng = check_random_state(random_state)
    if not stratify:
        return np.sort(rng.choice(y.size, max_rows, replace=False))

    classes = unique_labels(y)
    if max_rows < len(classes):
        raise ValueError("max_rows must leave at least one row per class.")
    _, membership, counts = np.unique(y, return_inverse=True, return_counts=True)
    capacity = counts - 1
    additional = max_rows - len(counts)
    proportions = additional * (capacity / capacity.sum())
    allocation = proportions.astype(int)
    remainder = additional - allocation.sum()
    order = np.argsort(-(proportions - allocation), kind="stable")
    allocation[order[:remainder]] += 1
    rows_by_class = np.split(np.argsort(membership, kind="stable"), np.cumsum(counts)[:-1])
    selected = [
        rng.choice(rows, size=extra + 1, replace=False)
        for rows, extra in zip(rows_by_class, allocation)
    ]
    return np.sort(np.concatenate(selected))


class _ContextBudgetEstimator(BaseEstimator):
    def __init__(self, estimator=None, *, max_rows: int = 512, random_state=42):
        self.estimator = estimator
        self.max_rows = max_rows
        self.random_state = random_state

    def _fit(self, X, y, default_estimator, *, stratify):
        check_consistent_length(X, y)
        indices = select_context_indices(
            y, max_rows=self.max_rows, stratify=stratify, random_state=self.random_state
        )
        context = X.iloc[indices] if hasattr(X, "iloc") else np.asarray(X)[indices]
        estimator = default_estimator() if self.estimator is None else clone(self.estimator)
        estimator.fit(context, np.asarray(y)[indices])
        self.estimator_ = estimator
        self.context_indices_ = indices
        for attribute in ("n_features_in_", "feature_names_in_"):
            if hasattr(estimator, attribute):
                setattr(self, attribute, getattr(estimator, attribute))
            else:
                self.__dict__.pop(attribute, None)
        return self

    def predict(self, X, **kwargs):
        """Forward prediction to the estimator fitted on the fixed context."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X, **kwargs)


class ContextBudgetClassifier(ClassifierMixin, _ContextBudgetEstimator):
    """Apply a fixed, class-stratified row budget to a Lattice classifier."""

    def fit(self, X, y):
        """Fit a cloned classifier on the selected training rows."""
        self._fit(X, y, LatticeClassifier, stratify=True)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X, **kwargs):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X, **kwargs)

    def decision_function(self, X, **kwargs):
        check_is_fitted(self, "estimator_")
        return self.estimator_.decision_function(X, **kwargs)


class ContextBudgetRegressor(RegressorMixin, _ContextBudgetEstimator):
    """Apply a fixed row budget to a Lattice regressor by uniform sampling."""

    def fit(self, X, y):
        """Fit a cloned regressor on the selected training rows."""
        return self._fit(X, y, LatticeRegressor, stratify=False)

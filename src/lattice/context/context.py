"""Fixed-size context selection for tabular inference."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from .._sklearn import LatticeClassifier, LatticeRegressor
from .._sklearn._clone import fresh_estimator
from ..data._labels import label_vector
from .balanced_context import BalancedContext, _check_query, _probabilities, _support_rows, _training_labels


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
    def __init__(self, estimator=None, *, max_rows: int = 512, random_state=42, n_subsets: int = 1):
        self.estimator = estimator
        self.max_rows = max_rows
        self.random_state = random_state
        self.n_subsets = n_subsets

    def _validate_n_subsets(self) -> int:
        if (
            isinstance(self.n_subsets, bool)
            or not isinstance(self.n_subsets, Integral)
            or self.n_subsets < 1
        ):
            raise ValueError("n_subsets must be a positive integer.")
        return int(self.n_subsets)

    def _subset_seeds(self, n_subsets: int) -> list:
        if n_subsets == 1:
            return [self.random_state]
        rng = check_random_state(self.random_state)
        return rng.randint(0, 2**31 - 1, n_subsets).tolist()

    def _fit(self, X, y, default_estimator, *, stratify, balanced=False):
        check_consistent_length(X, y)
        n_subsets = self._validate_n_subsets()
        seeds = self._subset_seeds(n_subsets)
        targets = _training_labels(X, y) if stratify else np.asarray(y)
        classes = set(targets) if stratify else None
        if balanced:
            _, ids, counts = np.unique(targets, return_inverse=True, return_counts=True)
            indices = [BalancedContext(self.max_rows, random_state=s)._draw(ids, counts)[0] for s in seeds]
        else:
            indices = [
                select_context_indices(targets, max_rows=self.max_rows, stratify=stratify, random_state=s)
                for s in seeds
            ]
        estimators = []
        for subset in indices:
            if stratify:
                context = _support_rows(X, subset)
                estimator = default_estimator() if self.estimator is None else fresh_estimator(self.estimator)
            else:
                context = X.iloc[subset] if hasattr(X, "iloc") else np.asarray(X)[subset]
                estimator = default_estimator() if self.estimator is None else clone(self.estimator)
            estimator.fit(context, targets[subset])
            if stratify:
                fitted = label_vector(getattr(estimator, "classes_", None), name="fitted classes")
                if len(fitted) != len(classes) or set(fitted) != classes:
                    raise ValueError("Fitted classes must match the training classes.")
            estimators.append(estimator)
        self.estimators_ = estimators
        self.context_indices_ = indices[0] if n_subsets == 1 else indices
        primary = estimators[0]
        for attribute in ("n_features_in_", "feature_names_in_"):
            if hasattr(primary, attribute):
                setattr(self, attribute, getattr(primary, attribute))
            else:
                self.__dict__.pop(attribute, None)
        return self

    def predict(self, X, **kwargs):
        """Forward prediction to the estimators fitted on the fixed contexts."""
        check_is_fitted(self, "estimators_")
        return np.mean([estimator.predict(X, **kwargs) for estimator in self.estimators_], axis=0)


class ContextBudgetClassifier(ClassifierMixin, _ContextBudgetEstimator):
    """Apply a fixed row budget to a Lattice classifier.

    The default stratified draw preserves class proportions approximately.
    Set sampling="balanced" to share the budget evenly across classes.
    Both modes use real rows only and return uncorrected probabilities.

    ``n_subsets`` fits one classifier per independent budget draw and averages
    their probabilities, so the ensemble covers ``n_subsets`` times more
    training rows at a linear cost in model fits. The default of one subset
    keeps a single classifier, whose own ensemble members share one context.

    Shrink the inner ``n_estimators`` to keep the total ensemble size, and
    therefore the inference cost, unchanged: four subsets of two members cover
    four times the rows of one subset of eight members.
    """

    def __init__(
        self, estimator=None, *, max_rows: int = 512, random_state=42,
        n_subsets: int = 1, sampling="stratified",
    ):
        super().__init__(estimator, max_rows=max_rows, random_state=random_state, n_subsets=n_subsets)
        self.sampling = sampling

    def fit(self, X, y):
        """Fit a cloned classifier on the selected training rows."""
        # A rejected training fold must not expose an earlier fit.
        for name in ("estimators_", "classes_", "context_indices_", "n_features_in_", "feature_names_in_"):
            self.__dict__.pop(name, None)
        if not isinstance(self.sampling, str) or self.sampling not in ("stratified", "balanced"):
            raise ValueError('sampling must be "stratified" or "balanced".')
        self._fit(X, y, LatticeClassifier, stratify=True, balanced=self.sampling == "balanced")
        self.classes_ = np.asarray(self.estimators_[0].classes_).copy()
        self.n_features_in_ = np.shape(X)[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = X.columns.to_numpy(copy=True)
        return self

    def predict_proba(self, X, **kwargs):
        check_is_fitted(self, "estimators_")
        _check_query(self, X)
        total = None
        for estimator in self.estimators_:
            aligned = _probabilities(estimator, X, self.classes_, **kwargs)
            total = aligned if total is None else total + aligned
        return total / len(self.estimators_)

    def predict(self, X, **kwargs):
        probabilities = self.predict_proba(X, **kwargs)
        return self.classes_[probabilities.argmax(axis=1)]

    def decision_function(self, X, **kwargs):
        check_is_fitted(self, "estimators_")
        _check_query(self, X)
        if any(not np.array_equal(m.classes_, self.classes_) for m in self.estimators_):
            raise ValueError("Decision scores require a shared class order.")
        scores = [np.asarray(estimator.decision_function(X, **kwargs)) for estimator in self.estimators_]
        return np.mean(scores, axis=0)


class ContextBudgetRegressor(RegressorMixin, _ContextBudgetEstimator):
    """Apply a fixed row budget to a Lattice regressor by uniform sampling."""

    def fit(self, X, y):
        """Fit a cloned regressor on the selected training rows."""
        return self._fit(X, y, LatticeRegressor, stratify=False)

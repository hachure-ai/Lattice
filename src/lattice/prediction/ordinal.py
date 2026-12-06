"""Cumulative ordinal classification using binary probability estimators."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.isotonic import isotonic_regression
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_consistent_length, check_is_fitted

__all__ = ["OrdinalClassifier"]


class OrdinalClassifier(ClassifierMixin, BaseEstimator):
    """Wrap a probabilistic classifier for ordered labels, such as risk levels.

    Parameters
    ----------
    estimator : estimator
        A cloneable binary classifier, such as ``LatticeClassifier``, with
        ``fit``, ``predict_proba`` and a fitted ``classes_`` attribute.
    class_order : sequence, optional
        The labels from lowest to highest. The default uses the declared order
        of an ordered pandas categorical target or sorts numeric labels. For
        other targets, supply the order explicitly.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        All levels in ascending order, including any declared but unobserved
        levels, which receive zero probability.
    estimators_ : tuple of estimators
        One fitted binary classifier per cut between observed levels, in
        ascending order. Each estimates the probability of being at or below
        its cut. Fit and inference therefore scale with the number of observed
        levels minus one.

    Notes
    -----
    The reduction follows Frank and Hall (2001). At prediction time, isotonic
    regression projects crossing cumulative estimates onto a nondecreasing
    sequence before differencing them into class probabilities.
    """

    def __init__(self, estimator: Any, *, class_order: Sequence[Any] | None = None):
        self.estimator = estimator
        self.class_order = class_order

    def fit(self, X: Any, y: Any, **fit_params: Any) -> OrdinalClassifier:
        """Fit the cut classifiers and forward ``fit_params`` to each fit."""
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) == 0:
            raise ValueError("y must be a nonempty one-dimensional vector of labels")
        check_consistent_length(X, labels)
        check_classification_targets(labels)
        order = self.class_order
        if order is None:
            dtype = getattr(y, "dtype", None)
            if getattr(dtype, "ordered", False):
                order = dtype.categories
            elif labels.dtype.kind in "biuf":
                order = np.unique(labels)
            else:
                raise ValueError("Supply class_order for labels without a numeric or declared categorical order")
        raw_order = np.asarray(order, dtype=object)
        if raw_order.ndim != 1 or len(raw_order) < 2:
            raise ValueError("class_order must contain at least two labels in a one-dimensional sequence")
        classes = np.asarray(raw_order.tolist())
        check_classification_targets(classes)
        if any(original != converted for original, converted in zip(raw_order, classes)):
            raise ValueError("class_order must use a consistent label type")
        ranks = {label: i for i, label in enumerate(classes)}
        if len(ranks) != len(classes):
            raise ValueError("class_order must contain unique labels")
        try:
            encoded = np.fromiter(
                (ranks[label] for label in np.asarray(y, dtype=object)), dtype=np.intp, count=len(labels),
            )
        except KeyError as exc:
            raise ValueError(f"Training label {exc.args[0]!r} is missing from class_order") from exc
        observed = np.unique(encoded)
        if len(observed) < 2:
            raise ValueError("Ordinal classification requires at least two observed training labels")
        if not callable(getattr(self.estimator, "predict_proba", None)):
            raise TypeError("estimator must implement predict_proba()")

        estimators, positive_indices = [], []
        for rank in observed[:-1]:
            fitted = clone(self.estimator).fit(X, (encoded <= rank).astype(np.int64), **fit_params)
            binary_classes = tuple(getattr(fitted, "classes_", ()))
            if binary_classes not in ((0, 1), (1, 0)):
                raise ValueError("The fitted binary estimator must have classes_ containing 0 and 1")
            estimators.append(fitted)
            positive_indices.append(binary_classes.index(1))

        self.classes_ = classes
        self.estimators_ = tuple(estimators)
        self._positive_indices_ = tuple(positive_indices)
        self._cdf_columns_ = np.searchsorted(observed, np.arange(len(classes) - 1), side="right")
        return self

    @property
    def n_features_in_(self) -> int:
        """Number of input features seen by the binary estimators during fit."""
        return self.estimators_[0].n_features_in_

    @property
    def feature_names_in_(self) -> np.ndarray:
        """Names of features seen during fit, when the binary estimator records them."""
        return self.estimators_[0].feature_names_in_

    def predict_cumulative_proba(self, X: Any) -> np.ndarray:
        """Return ``P(Y <= classes_[j])`` for each level except the highest."""
        check_is_fitted(self, "estimators_")
        estimates = []
        for estimator, positive_index in zip(self.estimators_, self._positive_indices_):
            probabilities = np.asarray(estimator.predict_proba(X), dtype=float)
            if probabilities.ndim != 2 or probabilities.shape[1] != 2:
                raise ValueError("Each binary predict_proba() must return two probability columns")
            check_consistent_length(X, probabilities)
            estimates.append(probabilities[:, positive_index])
        cdf = np.column_stack(estimates)
        if not np.isfinite(cdf).all() or (cdf < 0).any() or (cdf > 1).any():
            raise ValueError("Each binary predict_proba() must return finite probabilities between 0 and 1")
        crossing = np.flatnonzero((np.diff(cdf, axis=1) < 0).any(axis=1))
        for row in crossing:
            cdf[row] = isotonic_regression(cdf[row])
        padded = np.column_stack([np.zeros(len(cdf)), cdf, np.ones(len(cdf))])
        return padded[:, self._cdf_columns_]

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return nonnegative probability mass for each level in ``classes_``."""
        return np.diff(self.predict_cumulative_proba(X), axis=1, prepend=0.0, append=1.0)

    def predict(self, X: Any) -> np.ndarray:
        """Return the most probable label, resolving ties toward the lower level."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

    def predict_quantile(self, X: Any, q: float = 0.5) -> np.ndarray:
        """Return the first label with cumulative probability at least ``q``.

        The median (``q=0.5``) minimizes expected absolute error on ranks.
        """
        if not isinstance(q, Real) or not 0 < q <= 1:
            raise ValueError("q must be a number in (0, 1]")
        cumulative = self.predict_cumulative_proba(X)
        return self.classes_[(cumulative < q).sum(axis=1)]

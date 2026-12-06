"""Independent binary Lattice models for non-exclusive labels."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.sparse import csc_matrix, issparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from .._sklearn.sklearn_utils import _get_feature_names, _num_features, _num_samples, validate_data

__all__ = ["MultilabelClassifier"]


def _indicator(y: Any) -> np.ndarray | csc_matrix:
    target = csc_matrix(y, copy=True) if issparse(y) else np.asarray(y)
    if target.ndim != 2 or not all(target.shape):
        raise ValueError("y must be a nonempty 2D indicator matrix with one column per label")
    if issparse(target):
        target.sum_duplicates()
    values = target.data if issparse(target) else target
    try:
        valid = values.dtype.kind in "biufO" and np.isin(values, (0, 1)).all()
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("y must contain only binary indicators (0 or 1)")
    return target.astype(np.int8, copy=False)


def _label_names(values: Sequence[Any]) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("label names must be a sequence of distinct labels")
    names = tuple(values)
    try:
        if not names or len(set(names)) != len(names) or any(name is None or name != name for name in names):
            raise ValueError("label names must be distinct and non-missing")
    except TypeError as exc:
        raise ValueError("label names must be hashable and non-missing") from exc
    return names


def _align_targets(
    target: np.ndarray | csc_matrix, source_names: Sequence[Any] | None, names: tuple[Any, ...],
) -> np.ndarray | csc_matrix:
    if len(names) != target.shape[1]:
        raise ValueError(f"Expected {len(names)} target columns, got {target.shape[1]}")
    if source_names is None:
        return target
    positions = {name: i for i, name in enumerate(_label_names(source_names))}
    if positions.keys() != set(names):
        raise ValueError("The target column names must match the label names")
    return target[:, [positions[name] for name in names]] if tuple(positions) != names else target


def _threshold_values(
    threshold: float | Sequence[float] | Mapping[Any, float],
    names: Sequence[Any],
    *,
    default: float | np.ndarray = 0.5,
) -> np.ndarray:
    if isinstance(threshold, Mapping):
        unknown = threshold.keys() - set(names)
        if unknown:
            raise ValueError(f"Thresholds refer to unknown labels: {sorted(unknown, key=repr)!r}")
        values = np.broadcast_to(default, (len(names),))
        threshold = [threshold.get(name, value) for name, value in zip(names, values)]
    values = np.asarray(threshold, dtype=float)
    if values.ndim == 0:
        values = np.full(len(names), values.item())
    if values.shape != (len(names),) or not np.all((values > 0) & (values <= 1)):
        raise ValueError("Supply a threshold in (0, 1] for each label")
    return values.copy()


class MultilabelClassifier(ClassifierMixin, BaseEstimator):
    """Predict whether each of several non-exclusive labels applies to a row.

    ``estimator`` is a cloneable binary classifier such as ``LatticeClassifier``.
    This wrapper fits one copy per nonconstant label. Labels with no positive or
    no negative examples use their observed constant. Prediction returns
    marginal probabilities for each label in ``classes_`` order.

    ``label_names`` defaults to the target's column names, or to integer column
    indices for an unnamed matrix. For named targets it can change the output
    order. ``threshold`` is a scalar, a sequence in label order, or a mapping
    from label names to thresholds in ``(0, 1]``. Unspecified labels in a
    mapping use 0.5 at fit time, or their fitted threshold at prediction time.
    """

    def __init__(
        self,
        estimator: Any,
        *,
        label_names: Sequence[Any] | None = None,
        threshold: float | Sequence[float] | Mapping[Any, float] = 0.5,
    ):
        self.estimator = estimator
        self.label_names = label_names
        self.threshold = threshold

    def fit(self, X: Any, y: Any, **fit_params: Any) -> MultilabelClassifier:
        """Fit from a dense or sparse binary indicator matrix."""
        target = _indicator(y)
        source_names = getattr(y, "columns", None)
        names = self.label_names if self.label_names is not None else source_names
        names = _label_names(range(target.shape[1]) if names is None else names)
        return self._fit(X, _align_targets(target, source_names, names), names, fit_params)

    def fit_label_sets(self, X: Any, y: Iterable[Iterable[Any]], **fit_params: Any) -> MultilabelClassifier:
        """Fit from collections of labels, one collection per input row."""
        rows = []
        for labels in y:
            if isinstance(labels, (str, bytes)):
                raise ValueError("Each target row must be a collection of labels")
            rows.append(tuple(labels))
        names = None if self.label_names is None else _label_names(self.label_names)
        if names is not None:
            known = set(names)
            unknown = {label for row in rows for label in row if label not in known}
            if unknown:
                raise ValueError(f"Training target contains unknown labels: {sorted(unknown, key=repr)!r}")
        encoder = MultiLabelBinarizer(classes=names, sparse_output=True)
        target = _indicator(encoder.fit_transform(rows))
        return self._fit(X, target, _label_names(encoder.classes_), fit_params)

    def _fit(
        self, X: Any, target: np.ndarray | csc_matrix, names: tuple[Any, ...], fit_params: dict[str, Any],
    ) -> MultilabelClassifier:
        check_consistent_length(X, target)
        if getattr(X, "ndim", 2) != 2 or (n_features := _num_features(X)) == 0:
            raise ValueError("X must be a 2D array with at least one feature")
        feature_names = _get_feature_names(X)
        thresholds = _threshold_values(self.threshold, names)
        if not callable(getattr(self.estimator, "predict_proba", None)):
            raise TypeError("estimator must implement predict_proba()")

        estimators, defaults, positive_indices = [], [], []
        for i in range(target.shape[1]):
            binary = target.getcol(i).toarray().ravel() if issparse(target) else target[:, i]
            if np.all(binary == binary[0]):
                estimators.append(None)
                defaults.append(int(binary[0]))
                positive_indices.append(None)
                continue
            fitted = clone(self.estimator).fit(X, binary, **fit_params)
            classes = tuple(getattr(fitted, "classes_", ()))
            if classes not in ((0, 1), (1, 0)):
                raise ValueError("Each fitted binary estimator must have classes_ containing 0 and 1")
            estimators.append(fitted)
            defaults.append(None)
            positive_indices.append(classes.index(1))

        self.classes_ = np.fromiter(names, dtype=object, count=len(names))
        self.estimators_ = tuple(estimators)
        self.thresholds_ = thresholds
        self._constants_ = tuple(defaults)
        self._positive_indices_ = tuple(positive_indices)
        self.n_features_in_ = n_features
        if feature_names is not None:
            self.feature_names_in_ = feature_names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return ``P(label present)`` with shape ``(n_samples, n_labels)``."""
        check_is_fitted(self, "estimators_")
        if getattr(X, "ndim", 2) != 2:
            raise ValueError("X must be a 2D array with at least one feature")
        validate_data(self, X, reset=False, skip_check_array=True)
        n_rows = _num_samples(X)
        output = np.empty((n_rows, len(self.classes_)))
        if n_rows == 0:
            return output
        for i, estimator in enumerate(self.estimators_):
            if estimator is None:
                output[:, i] = self._constants_[i]
                continue
            binary = np.asarray(estimator.predict_proba(X), dtype=float)
            if binary.shape != (n_rows, 2):
                raise ValueError("Each binary predict_proba() must return two columns with one row per sample")
            output[:, i] = binary[:, self._positive_indices_[i]]
        if not np.all((output >= 0) & (output <= 1)):
            raise ValueError("Each binary predict_proba() must return finite probabilities between 0 and 1")
        return output

    def predict(
        self, X: Any, *, threshold: float | Sequence[float] | Mapping[Any, float] | None = None,
    ) -> np.ndarray:
        """Return indicators using fitted thresholds with optional overrides."""
        check_is_fitted(self, "estimators_")
        values = self.thresholds_ if threshold is None else _threshold_values(
            threshold, self.classes_, default=self.thresholds_,
        )
        return (self.predict_proba(X) >= values).astype(np.int8)

    def predict_labels(
        self, X: Any, *, threshold: float | Sequence[float] | Mapping[Any, float] | None = None,
    ) -> list[tuple[Any, ...]]:
        """Return the selected label names for each row in ``classes_`` order."""
        indicators = self.predict(X, threshold=threshold)
        return [tuple(self.classes_[row.astype(bool)]) for row in indicators]

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Return subset accuracy, requiring the complete label set to match."""
        check_is_fitted(self, "estimators_")
        target = _align_targets(_indicator(y), getattr(y, "columns", None), tuple(self.classes_))
        check_consistent_length(X, target)
        if issparse(target) and target.shape[1] == 1:
            target = target.toarray()
        return float(accuracy_score(target, self.predict(X), sample_weight=sample_weight))

    def _more_tags(self):
        return {"multilabel": True, "multioutput": True, "multioutput_only": True}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_label = True
        tags.target_tags.multi_output = True
        tags.target_tags.single_output = False
        return tags

"""Fit standalone scikit-learn students to predictions from a tabular teacher."""

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils.validation import check_consistent_length


def _student(estimator):
    if estimator is not None:
        return clone(estimator)
    return RandomForestRegressor(n_estimators=32, max_depth=8, random_state=42, n_jobs=1)


@dataclass(frozen=True)
class DistilledClassifier:
    """A standalone predictor returned by ``distill_classifier``."""

    student: object
    classes_: np.ndarray

    def predict_proba(self, X) -> np.ndarray:
        """Predict probability rows in the teacher's original class order."""
        prediction = np.asarray(self.student.predict(X), dtype=np.float64)
        check_consistent_length(X, prediction)
        if (
            prediction.ndim != 2 or prediction.shape[1] != len(self.classes_)
            or not np.isfinite(prediction).all()
        ):
            raise ValueError("The student must predict one finite score per sample and class.")
        scores = np.clip(prediction, 0, 1)
        totals = scores.sum(axis=1, keepdims=True)
        if (totals == 0).any():
            raise ValueError("The student returned a row with no positive class scores.")
        return scores / totals

    def predict(self, X) -> np.ndarray:
        """Predict the class with the highest student probability."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def distill_classifier(teacher, X, *, student=None) -> DistilledClassifier:
    """Fit a multi-output regressor to a fitted teacher's soft class labels.

    ``X`` is a representative transfer table and needs no target labels. The
    returned object retains only the fitted student and class order. The
    default student accepts numeric features. For mixed columns, pass a
    cloneable multi-output regression pipeline with its own preprocessing.
    """
    classes = np.asarray(teacher.classes_)
    if classes.ndim != 1 or classes.size < 2:
        raise ValueError("The teacher must expose at least two fitted classes.")
    targets = np.asarray(teacher.predict_proba(X), dtype=np.float64)
    check_consistent_length(X, targets)
    if (
        targets.ndim != 2 or targets.shape[1] != len(classes)
        or not np.isfinite(targets).all() or np.any(targets < 0)
        or not np.allclose(targets.sum(axis=1), 1.0)
    ):
        raise ValueError("The teacher must return finite probability rows in class order.")
    fitted = _student(student)
    fitted.fit(X, targets)
    return DistilledClassifier(fitted, classes.copy())


def distill_regressor(teacher, X, *, student=None):
    """Fit and return a regressor that imitates a fitted teacher's point predictions."""
    targets = np.asarray(teacher.predict(X), dtype=np.float64)
    check_consistent_length(X, targets)
    if targets.ndim != 1 or not np.isfinite(targets).all():
        raise ValueError("The teacher must return one finite prediction per row.")
    fitted = _student(student)
    fitted.fit(X, targets)
    return fitted

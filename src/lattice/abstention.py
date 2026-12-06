"""Calibrate a reject option for a fitted probability classifier."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_consistent_length


@dataclass(frozen=True)
class AbstentionCalibration:
    """Selected threshold and its held-out error and coverage statistics."""

    threshold: float | None
    n_samples: int
    n_accepted: int
    n_errors: int
    error_upper_bound: float | None

    @property
    def coverage(self) -> float:
        return self.n_accepted / self.n_samples


@dataclass(frozen=True)
class SelectivePredictions:
    """Proposed labels, their probabilities, and an acceptance mask."""

    labels: np.ndarray
    confidence: np.ndarray
    accepted: np.ndarray


@dataclass(frozen=True)
class CalibratedAbstention:
    """A fitted classifier with an independently calibrated rejection rule."""

    classifier: object
    classes: np.ndarray
    calibration: AbstentionCalibration

    def predict_with_abstention(self, X) -> SelectivePredictions:
        """Return proposed labels and a mask identifying accepted predictions."""
        if not np.array_equal(self.classes, _classes(self.classifier)):
            raise ValueError("The classifier's classes have changed since calibration")
        labels, scores = _class_scores(self.classifier, self.classes, X)
        threshold = self.calibration.threshold
        accepted = np.zeros(len(scores), dtype=bool) if threshold is None else scores >= threshold
        return SelectivePredictions(labels, scores, accepted)


def calibrate_abstention(
    classifier,
    X,
    y,
    *,
    max_error: float,
    confidence: float = 0.95,
    thresholds=None,
) -> CalibratedAbstention:
    """Choose a minimum class probability to meet a conditional error target.

    Reserve an independent, labeled calibration set from the deployment
    distribution. Fix the classifier and candidate thresholds before looking
    at this set. Each candidate receives a one-sided Clopper–Pearson bound
    with Bonferroni correction across the grid. At the specified confidence
    level, the selected rule's error rate among accepted future predictions
    is at most ``max_error`` under independent, identically distributed
    calibration and future data. Recalibrate after changing the fitted model.

    The default grid is 21 equally spaced thresholds between zero and one.
    Select the lowest threshold whose bound meets the target. If no threshold
    qualifies, the returned rule abstains on every row and its threshold and
    bound are ``None``.
    """
    if not 0 < max_error < 1 or not 0 < confidence < 1:
        raise ValueError("max_error and confidence must both be between zero and one")
    grid = np.linspace(0, 1, 21) if thresholds is None else np.asarray(thresholds, dtype=float)
    if (
        grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
        or np.any((grid < 0) | (grid > 1))
    ):
        raise ValueError("thresholds must be a nonempty vector of finite probabilities")
    grid = np.unique(grid)

    classes = _classes(classifier)
    labels, scores = _class_scores(classifier, classes, X)
    y = np.asarray(y)
    if len(scores) == 0:
        raise ValueError("At least one calibration row is required")
    if y.shape != scores.shape or not np.isin(y, classes).all():
        raise ValueError("Provide one valid fitted class label per calibration row")

    order = np.argsort(scores)
    starts = np.searchsorted(scores[order], grid, side="left")
    cumulative_errors = np.r_[0, np.cumsum(labels[order] != y[order])]
    accepted = len(y) - starts
    errors = cumulative_errors[-1] - cumulative_errors[starts]
    testable = errors < accepted
    bounds = np.ones(len(grid))
    bounds[testable] = beta.isf(
        (1 - confidence) / len(grid),
        errors[testable] + 1,
        accepted[testable] - errors[testable],
    )
    eligible = np.flatnonzero(bounds <= max_error)
    if len(eligible):
        i = eligible[0]
        calibration = AbstentionCalibration(
            float(grid[i]), len(y), int(accepted[i]), int(errors[i]), float(bounds[i]),
        )
    else:
        calibration = AbstentionCalibration(None, len(y), 0, 0, None)
    return CalibratedAbstention(classifier, classes.copy(), calibration)


def _classes(classifier):
    if not hasattr(classifier, "classes_"):
        raise NotFittedError("Fit the classifier before calibrating abstention")
    classes = np.asarray(classifier.classes_)
    if classes.ndim != 1 or len(classes) < 2:
        raise ValueError("Abstention calibration requires at least two fitted classes")
    return classes


def _class_scores(classifier, classes, X):
    probabilities = np.asarray(classifier.predict_proba(X), dtype=float)
    if (
        probabilities.ndim != 2 or probabilities.shape[1] != len(classes)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=1e-5, atol=1e-7)
    ):
        raise ValueError("predict_proba must return one normalized probability per fitted class")
    check_consistent_length(X, probabilities)
    indices = np.argmax(probabilities, axis=1)
    return classes[indices], probabilities[np.arange(len(probabilities)), indices]

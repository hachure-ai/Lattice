"""Split conformal prediction sets for binary and multiclass classification."""

import math

import numpy as np
from sklearn.exceptions import NotFittedError


class ConformalClassifier:
    """Calibrate label sets for an already fitted probabilistic classifier.

    Fit the classifier first and calibrate on separate labeled data. Coverage
    is marginal under exchangeability of calibration and future examples.
    A prediction set can contain zero, one, or several of the fitted classes.
    Recalibrate when the underlying classifier is refit.
    """

    def __init__(self, classifier, *, coverage: float = 0.9):
        self.classifier = classifier
        self.coverage = coverage

    def _scores(self, X, classes) -> np.ndarray:
        probabilities = np.asarray(self.classifier.predict_proba(X), dtype=np.float64)
        if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
            raise ValueError("The classifier must return one probability column per fitted class.")
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0)
        ):
            raise ValueError("The classifier must return finite probability rows summing to one.")
        return 1 - probabilities

    def calibrate(self, X, y):
        """Calibrate the finite-sample cutoff for the score ``1 - p(class)``."""
        if not hasattr(self.classifier, "classes_"):
            raise NotFittedError("Fit the classifier before calibrating prediction sets.")
        coverage = float(self.coverage)
        if not 0 < coverage < 1:
            raise ValueError("coverage must be strictly between 0 and 1.")
        classes = np.asarray(self.classifier.classes_)
        if classes.ndim != 1 or classes.size < 2:
            raise ValueError("Prediction sets require at least two fitted classes.")
        scores = self._scores(X, classes)
        labels = np.asarray(y)
        if labels.shape != (len(scores),) or labels.size == 0:
            raise ValueError("Supply one calibration label per probability row.")
        indices = {label: index for index, label in enumerate(classes)}
        try:
            target_columns = np.array([indices[label] for label in labels])
        except KeyError as error:
            raise ValueError("Calibration labels must belong to the fitted classes.") from error

        true_scores = scores[np.arange(len(scores)), target_columns]
        rank = math.ceil((len(true_scores) + 1) * coverage)
        # The conservative finite-sample result is the full class set when the
        # requested rank lies just beyond the observed calibration scores.
        self.cutoff_ = float(np.partition(true_scores, rank - 1)[rank - 1]) if rank <= len(scores) else 1.0
        self.classes_ = classes.copy()
        self.coverage_ = coverage
        self._calibrated_classifier = self.classifier
        return self

    def predict_mask(self, X) -> np.ndarray:
        """Return one Boolean inclusion mask per row in fitted class order."""
        if not hasattr(self, "cutoff_") or self.classifier is not self._calibrated_classifier:
            raise NotFittedError("Calibrate the fitted classifier before predicting sets.")
        if not np.array_equal(self.classes_, self.classifier.classes_):
            raise ValueError("The classifier's classes changed; calibrate it again.")
        return self._scores(X, self.classes_) <= self.cutoff_

    def predict_sets(self, X) -> list[np.ndarray]:
        """Return the included labels for each query."""
        return [self.classes_[mask] for mask in self.predict_mask(X)]

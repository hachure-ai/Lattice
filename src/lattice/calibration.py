"""Post-hoc probability calibration for fitted classifiers."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.exceptions import NotFittedError


class TemperatureScaledClassifier:
    """Fit one probability temperature on independent labeled data.

    Supports binary and multiclass classifiers with ``predict_proba``.
    Temperature scaling changes the confidence assigned to each class while
    preserving the predicted class ranking. Fit the classifier first and
    recalibrate after any subsequent refit.
    """

    def __init__(self, classifier):
        self.classifier = classifier

    def _log_probabilities(self, X, classes) -> np.ndarray:
        probabilities = np.asarray(self.classifier.predict_proba(X), dtype=np.float64)
        if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
            raise ValueError("The classifier must return one probability column per fitted class.")
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0)
        ):
            raise ValueError("The classifier must return finite probability rows summing to one.")
        return np.log(np.maximum(probabilities, np.finfo(np.float64).tiny))

    def calibrate(self, X, y):
        """Minimize log loss on calibration rows, retaining temperature one if better."""
        if not hasattr(self.classifier, "classes_"):
            raise NotFittedError("Fit the underlying classifier before calibrating it.")
        classes = np.asarray(self.classifier.classes_)
        if classes.ndim != 1 or classes.size < 2:
            raise ValueError("Temperature scaling requires at least two fitted classes.")
        scores = self._log_probabilities(X, classes)
        labels = np.asarray(y)
        if labels.shape != (len(scores),) or labels.size == 0:
            raise ValueError("Supply one validation label per probability row.")
        indices = {label: index for index, label in enumerate(classes)}
        try:
            target_columns = np.array([indices[label] for label in labels])
        except KeyError as error:
            raise ValueError("Validation labels must belong to the fitted classes.") from error

        rows = np.arange(len(scores))

        def log_loss(log_temperature):
            scaled = scores * np.exp(-log_temperature)
            return (logsumexp(scaled, axis=1) - scaled[rows, target_columns]).mean()

        baseline = float(log_loss(0.0))
        optimum = minimize_scalar(log_loss, method="bounded", bounds=(np.log(0.05), np.log(20.0)))
        improved = optimum.success and optimum.fun < baseline
        self.temperature_ = float(np.exp(optimum.x)) if improved else 1.0
        self.calibration_loss_ = float(optimum.fun) if improved else baseline
        self.uncalibrated_loss_ = baseline
        self.classes_ = classes.copy()
        self._calibrated_classifier = self.classifier
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return calibrated probabilities in the fitted class order."""
        if not hasattr(self, "temperature_") or self.classifier is not self._calibrated_classifier:
            raise NotFittedError("Calibrate the fitted classifier before predicting probabilities.")
        if not np.array_equal(self.classes_, self.classifier.classes_):
            raise ValueError("The classifier's classes changed; calibrate it again.")
        return softmax(self._log_probabilities(X, self.classes_) / self.temperature_, axis=1)

    def predict(self, X) -> np.ndarray:
        """Return the class with the highest calibrated probability."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

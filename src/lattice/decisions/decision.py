"""Opt-in decision rules for fitted classifiers."""

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.metrics import precision_recall_curve


class BinaryDecisionThreshold:
    """Turn the probabilities of a fitted binary classifier into class labels.

    The positive class defaults to ``classifier.classes_[1]``. A sample is
    positive when its predicted probability meets or exceeds ``threshold``.
    Call ``tune`` on separate labeled rows to optimize the threshold for F-beta.
    """

    def __init__(self, classifier, *, threshold: float = 0.5, positive_label=None):
        self.classifier = classifier
        self.threshold = threshold
        self.positive_label = positive_label

    def _probabilities(self, X):
        if not hasattr(self.classifier, "classes_"):
            raise NotFittedError("Fit the classifier before applying a decision threshold.")
        classes = np.asarray(self.classifier.classes_)
        if classes.shape != (2,):
            raise ValueError("A decision threshold requires a binary classifier.")
        index = 1
        if self.positive_label is not None:
            matches = np.flatnonzero(classes == self.positive_label)
            if matches.size != 1:
                raise ValueError("positive_label must match one of the fitted classes.")
            index = int(matches[0])

        probabilities = np.asarray(self.classifier.predict_proba(X), dtype=np.float64)
        if probabilities.ndim != 2 or probabilities.shape[1] != 2:
            raise ValueError("The classifier must return two probability columns.")
        scores = probabilities[:, index]
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Positive class probabilities must be finite and in [0, 1].")
        return classes, index, scores

    def predict(self, X) -> np.ndarray:
        """Return labels from the current threshold."""
        threshold = float(self.threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")
        classes, index, scores = self._probabilities(X)
        return classes[np.where(scores >= threshold, index, 1 - index)]

    def tune(self, X, y, *, beta: float = 1.0):
        """Select the threshold with highest validation F-beta.

        Values of beta above 1 favor recall. Ties choose the higher threshold.
        The underlying classifier and its probabilities are reused as fitted.
        """
        beta = float(beta)
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be finite and positive.")
        classes, index, scores = self._probabilities(X)
        y = np.asarray(y)
        if y.shape != scores.shape or not np.isin(y, classes).all():
            raise ValueError("Validation labels must match the samples and fitted classes.")
        positive = y == classes[index]
        if not positive.any() or positive.all():
            raise ValueError("Validation labels must contain both classes.")

        precision, recall, thresholds = precision_recall_curve(positive, scores)
        precision, recall = precision[:-1], recall[:-1]
        norm = np.hypot(1, beta)
        denominator = (beta / norm) ** 2 * precision + (1 / norm) ** 2 * recall
        values = np.divide(
            precision * recall, denominator, out=np.zeros_like(recall), where=denominator > 0
        )
        self.threshold = float(thresholds[np.flatnonzero(values == values.max())[-1]])
        return self

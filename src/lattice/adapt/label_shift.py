"""Estimate new class priors from an unlabeled target sample."""

from numbers import Integral

import numpy as np
from scipy.special import softmax
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_consistent_length


def _log(values):
    return np.log(values, out=np.full_like(values, -np.inf), where=values > 0)


class LabelShiftClassifier:
    """Adapt a fitted probabilistic classifier to a change in class prevalence.

    Use a representative source reference set and an unlabeled target set.
    This method assumes that features conditional on class follow the same
    distribution in both domains and that source probabilities are calibrated.
    The underlying classifier remains reusable across target domains.

    A class that is absent from the target sample drives its estimate toward
    zero only in the limit, so the fit typically stops at ``max_iter`` with
    ``converged_`` false and a small positive prior. Check ``converged_``
    before trusting ``target_prior_``.
    """

    def __init__(self, classifier, *, max_iter: int = 200, tol: float = 1e-7):
        self.classifier = classifier
        self.max_iter = max_iter
        self.tol = tol

    def _probabilities(self, X, classes):
        probabilities = np.asarray(self.classifier.predict_proba(X), dtype=np.float64)
        check_consistent_length(X, probabilities)
        if (
            probabilities.ndim != 2 or probabilities.shape[1] != len(classes) or not len(probabilities)
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0)
        ):
            raise ValueError("The classifier must return nonempty, normalized probabilities in class order.")
        return probabilities

    def adapt(self, X_source, X_target):
        """Estimate target class priors by expectation-maximization."""
        if not hasattr(self.classifier, "classes_"):
            raise NotFittedError("Fit the classifier before estimating a label shift.")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, Integral) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        tol = float(self.tol)
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be positive and finite.")
        classes = np.asarray(self.classifier.classes_)
        if classes.ndim != 1 or classes.size < 2:
            raise ValueError("Label shift requires at least two fitted classes.")

        source_prior = self._probabilities(X_source, classes).mean(axis=0)
        if np.any(source_prior <= 0):
            raise ValueError("Every fitted class needs positive probability in the source reference set.")
        source_prior /= source_prior.sum()
        log_source = np.log(source_prior)
        log_likelihood = _log(self._probabilities(X_target, classes)) - log_source
        target_prior = source_prior.copy()
        converged = False
        for iteration in range(1, self.max_iter + 1):
            estimate = softmax(log_likelihood + _log(target_prior), axis=1).mean(axis=0)
            converged = np.max(np.abs(estimate - target_prior)) <= tol
            target_prior = estimate
            if converged:
                break

        self.classes_ = classes.copy()
        self.source_prior_ = source_prior
        self.target_prior_ = target_prior
        self.log_weights_ = _log(target_prior) - log_source
        self.n_iter_ = iteration
        self.converged_ = converged
        self._adapted_classifier = self.classifier
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Reweight source probabilities by the estimated target priors."""
        if not hasattr(self, "log_weights_") or self.classifier is not self._adapted_classifier:
            raise NotFittedError("Adapt the fitted classifier before predicting target probabilities.")
        if not np.array_equal(self.classes_, self.classifier.classes_):
            raise ValueError("The classifier's classes changed; adapt it again.")
        log_scores = _log(self._probabilities(X, self.classes_)) + self.log_weights_
        if not np.isfinite(log_scores.max(axis=1)).all():
            raise ValueError("A query assigns probability only to excluded target classes.")
        return softmax(log_scores, axis=1)

    def predict(self, X) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

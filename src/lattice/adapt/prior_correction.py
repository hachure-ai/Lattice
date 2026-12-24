"""Restore training priors after balancing a classification context."""

# Inspired by TabKit and TabPFN (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/728c8180d57bb0fc22886045f31a03d593eb3739/src/tabkit/ensemble/prior.py
# https://github.com/PriorLabs/TabPFN/blob/711dba400013ee4e4a8f5e850c4399f7191882e8/src/tabpfn/downsample_correction.py

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeClassifier
from .._sklearn._clone import _components, fresh_estimator
from ..context._smote import _augment, _categorical_mask
from ..context.balanced_context import BalancedContext, _check_query, _probabilities, _support_rows, _training_labels
from ..context.context import ContextBudgetClassifier
from ..data._labels import label_vector


def _check_estimator(estimator, *, synthetic_rows, context_size):
    if not callable(getattr(estimator, "predict_proba", None)):
        raise TypeError("Supply a cloneable classifier with predict_proba.")
    for part in _components(estimator):
        params = part.get_params(deep=False)
        if isinstance(part, (ContextBudgetClassifier, PriorCorrectionClassifier)) or hasattr(part, "fit_resample"):
            raise ValueError("A second sampler or prior correction would change the effective priors.")
        if params.get("class_weight") is not None:
            raise ValueError("Disable class weighting before prior correction.")
        if not synthetic_rows:
            continue
        # Some boosters split off validation rows via n_iter_no_change,
        # without exposing a separate early_stopping switch.
        early = params.get("early_stopping", False)
        if "early_stopping" not in params and "validation_fraction" in params:
            early = params.get("n_iter_no_change") is not None
        if early == "auto":
            # sklearn enables automatic early stopping above 10,000 rows.
            from sklearn.ensemble import HistGradientBoostingClassifier

            if isinstance(part, HistGradientBoostingClassifier):
                early = context_size > 10_000 and part.validation_fraction is not None
        if "cv" in params or early or params.get("probability") is True or params.get("oob_score"):
            raise ValueError("Fit SMOTE inside each training fold, without internal validation.")


class PriorCorrectionClassifier(ClassifierMixin, BaseEstimator):
    """Fit a classifier on a balanced context and restore training priors.

    The default estimator is LatticeClassifier. Pass a BalancedContext to
    control the row budget and seed. With oversampling="smote", fill missing
    slots using at most k_neighbors neighbors from the same training class.
    Declare integer-coded categories by position in categorical_indices.

    Correction assumes that sampling preserves the within-class feature
    distributions and training proportions represent deployment. Synthesis
    can violate the first assumption. Fit inside each training fold.

    context_indices_ contains only real positions. n_synthetic_ counts
    appended rows. class_prior_ and context_prior_ follow classes_ order.
    """

    def __init__(
        self, estimator=None, context_selector=None, *, oversampling=None,
        k_neighbors: int = 5, categorical_indices=None,
    ):
        self.estimator = estimator
        self.context_selector = context_selector
        self.oversampling = oversampling
        self.k_neighbors = k_neighbors
        self.categorical_indices = categorical_indices

    def fit(self, X, y):
        """Learn both priors from this training partition alone."""
        for name in ("estimator_", "classes_", "context_indices_", "n_synthetic_",
                     "class_prior_", "context_prior_", "n_features_in_", "feature_names_in_"):
            self.__dict__.pop(name, None)
        if self.oversampling is not None and (
            not isinstance(self.oversampling, str) or self.oversampling != "smote"
        ):
            raise ValueError('oversampling must be None or "smote".')
        if (isinstance(self.k_neighbors, bool) or not isinstance(self.k_neighbors, Integral)
                or self.k_neighbors < 1):
            raise ValueError("k_neighbors must be a positive integer.")
        policy = BalancedContext() if self.context_selector is None else self.context_selector
        if not isinstance(policy, BalancedContext):
            raise TypeError("context_selector must be a BalancedContext.")
        smote = self.oversampling == "smote"
        labels = _training_labels(X, y)
        classes, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
        model = LatticeClassifier() if self.estimator is None else fresh_estimator(self.estimator)
        rows, quota = policy._draw(ids, counts, synthesize=smote)
        size = int(quota.sum())
        synthetic = size - len(rows)
        _check_estimator(model, synthetic_rows=synthetic, context_size=size)
        support = _support_rows(X, rows)
        categories = self.categorical_indices
        if categories is None:
            categories = getattr(model, "categorical_indices", None)
        if (synthetic and categories is None and isinstance(model, LatticeClassifier)
                and model._use_lattice_preprocessing()):
            # Infer from real rows. Interpolation could turn a low-cardinality
            # integer category into a continuous feature before the model sees it.
            from .._sklearn.lattice_preprocessing.ensemble import LatticeEncoder

            categories = LatticeEncoder().fit(support).category_indices_
        categorical = _categorical_mask(support, categories)
        if categorical is not None and isinstance(model, LatticeClassifier):
            model.set_params(categorical_indices=np.flatnonzero(categorical).tolist())

        sampled = ids[rows]
        if synthetic:
            support, sampled = _augment(
                support, sampled, quota, categorical=categorical,
                k_neighbors=self.k_neighbors, random_state=policy.random_state,
            )
        model.fit(support, classes[sampled])
        for part in _components(model):
            used = getattr(part, "context_indices_", None)
            if used is not None and not np.array_equal(used, np.arange(len(sampled))):
                raise ValueError("The classifier changed the sampled context.")
        fitted = label_vector(getattr(model, "classes_", None), name="fitted classes")
        if len(fitted) != len(classes) or set(fitted) != set(classes):
            raise ValueError("Fitted classes must match the training classes.")
        order = np.searchsorted(classes, fitted)
        self.classes_ = fitted.copy()
        self.class_prior_ = counts[order] / len(y)
        self.context_prior_ = np.bincount(sampled)[order] / len(sampled)
        self.context_indices_ = rows
        self.n_synthetic_ = len(sampled) - len(rows)
        self.n_features_in_ = support.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = X.columns.to_numpy(copy=True)
        self.estimator_ = model
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Scale class probabilities by the training-to-context prior ratio."""
        check_is_fitted(self, "estimator_")
        _check_query(self, X)
        if not np.array_equal(self.estimator_.classes_, self.classes_):
            raise ValueError("Classifier classes changed. Fit the wrapper again.")
        probabilities = _probabilities(self.estimator_, X, self.classes_)
        adjusted = probabilities * (self.class_prior_ / self.context_prior_)
        return adjusted / adjusted.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        """Choose the class with the highest corrected probability."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]

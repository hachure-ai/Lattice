"""Weighted combinations of already-fitted tabular predictors."""

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_consistent_length


def _weighted_estimators(estimators, weights):
    models = tuple(estimators)
    weights = np.ones(len(models)) if weights is None else np.asarray(weights, dtype=np.float64)
    if (
        weights.shape != (len(models),) or not np.isfinite(weights).all()
        or np.any(weights < 0) or not np.any(weights > 0)
    ):
        raise ValueError("Supply one finite nonnegative weight per estimator, with positive total weight.")
    normalized = weights / weights.max()
    normalized /= normalized.sum()
    return tuple((model, weight) for model, weight in zip(models, normalized) if weight > 0)


class FittedClassifierEnsemble:
    """Average fitted classifiers' probabilities in a common class order.

    Each positive-weight classifier contributes its own fitted classes. Any
    class missing from that member receives zero probability for that member.
    Recreate the ensemble if a member's class order changes after refitting.
    """

    def __init__(self, estimators, *, weights=None):
        models = []
        for estimator, weight in _weighted_estimators(estimators, weights):
            if not hasattr(estimator, "classes_"):
                raise NotFittedError("Fit each classifier before constructing the ensemble.")
            classes = np.asarray(estimator.classes_)
            if classes.ndim != 1 or not classes.size or len(set(classes)) != len(classes):
                raise ValueError("Each classifier must expose distinct fitted classes.")
            models.append((estimator, weight, classes.copy()))
        self.classes_ = unique_labels(*(classes for _, _, classes in models))
        columns = {label: index for index, label in enumerate(self.classes_)}
        self._models = tuple(
            (estimator, weight, classes, [columns[label] for label in classes])
            for estimator, weight, classes in models
        )

    def predict_proba(self, X) -> np.ndarray:
        """Average probability rows after aligning each model's columns."""
        aggregate = None
        for estimator, weight, classes, columns in self._models:
            if not np.array_equal(classes, estimator.classes_):
                raise ValueError("A classifier's classes changed; rebuild the ensemble.")
            probabilities = np.asarray(estimator.predict_proba(X), dtype=np.float64)
            check_consistent_length(X, probabilities)
            if (
                probabilities.ndim != 2 or probabilities.shape[1] != len(classes)
                or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
                or not np.allclose(probabilities.sum(axis=1), 1.0)
            ):
                raise ValueError("Each classifier must return finite normalized probabilities in class order.")
            if aggregate is None:
                aggregate = np.zeros((len(probabilities), len(self.classes_)))
            aggregate[:, columns] += weight * probabilities
        return aggregate

    def predict(self, X) -> np.ndarray:
        """Choose the class with the highest pooled probability."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class FittedRegressorEnsemble:
    """Average point predictions or pool quantiles from fitted regressors."""

    def __init__(self, estimators, *, weights=None):
        self._models = _weighted_estimators(estimators, weights)

    def predict(self, X, *, output_type: str = "mean", alphas=None) -> np.ndarray:
        """Average means, medians, or values at each requested quantile level.

        Median and quantile modes require compatible distributional regressors.
        Quantile pooling averages values at common ranks across the models.
        """
        if output_type not in ("mean", "median", "quantiles"):
            raise ValueError("output_type must be 'mean', 'median', or 'quantiles'.")
        if output_type == "quantiles":
            levels = np.asarray([0.1, 0.5, 0.9] if alphas is None else alphas, dtype=np.float64)
            if levels.ndim != 1 or not levels.size or not ((0 < levels) & (levels < 1)).all():
                raise ValueError("alphas must be a nonempty vector of levels in (0, 1).")

        aggregate = None
        for estimator, weight in self._models:
            if output_type == "quantiles":
                prediction = estimator.predict(X, output_type="quantiles", alphas=levels.tolist())
            elif output_type == "median":
                prediction = estimator.predict(X, output_type="median")
            else:
                prediction = estimator.predict(X)
            prediction = np.asarray(prediction, dtype=np.float64)
            check_consistent_length(X, prediction)
            if output_type == "quantiles":
                valid_shape = prediction.ndim == 2 and prediction.shape[1] == len(levels)
            else:
                valid_shape = prediction.ndim == 1
            if not valid_shape or not np.isfinite(prediction).all():
                raise ValueError("Each regressor must return the requested finite predictions for every row.")
            if aggregate is None:
                aggregate = np.zeros_like(prediction)
            aggregate += weight * prediction
        return aggregate

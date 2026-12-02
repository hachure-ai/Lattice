"""Learn weights for blending existing classifier or regressor predictions."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class EnsembleWeights:
    """Nonnegative member weights and their loss on the supplied labels."""

    weights: np.ndarray
    metric: Literal["mse", "log_loss"]
    uniform_loss: float
    fitted_loss: float
    classes: np.ndarray | None

    def combine(self, predictions) -> np.ndarray:
        """Blend new member predictions using the same member and class order."""
        members = _members(predictions)
        expected = (len(self.weights),)
        if self.classes is not None:
            expected += (len(self.classes),)
        if members.shape[1:] != expected:
            raise ValueError("predictions must match the fitted member and class dimensions")
        return np.tensordot(members, self.weights, axes=(1, 0))


def learn_ensemble_weights(
    predictions,
    y,
    *,
    classes=None,
    sample_weight=None,
) -> EnsembleWeights:
    """Fit a convex combination of predictions on held-out labeled rows.

    For regression, pass ``(n_rows, n_members)`` point predictions to minimize
    mean squared error. For classification, pass ``(n_rows, n_members,
    n_classes)`` class probabilities to minimize log loss. The class axis
    must follow ``classes`` or the default class indices ``0, 1, ...``.

    Members can be distinct estimators or ensemble views of the same model.
    Use held-out or out-of-fold predictions when fitting weights and separate
    test predictions when measuring generalization. The optional sample weights
    affect both the fitted and uniform-weight validation losses.
    """
    members = _members(predictions)
    y = np.asarray(y)
    if len(members) == 0 or y.shape != (len(members),):
        raise ValueError("Provide one label per row of nonempty member predictions")
    n_members = members.shape[1]
    uniform = np.full(n_members, 1 / n_members)
    weights = _sample_weights(sample_weight, len(y))

    if members.ndim == 2:
        if classes is not None:
            raise ValueError("classes is used only with classification probabilities")
        metric = "mse"
        targets = np.asarray(y, dtype=float)
        if not np.isfinite(targets).all():
            raise ValueError("regression targets must be finite")
        active = weights > 0
        residuals = members[active] - targets[active, None]
        if not np.isfinite(residuals).all():
            raise ValueError("regression residuals must be finite")
        scale = float(np.max(np.abs(residuals))) or 1.0
        design = residuals / scale
        weights = weights[active]

        def objective(blend_weights):
            residual = design @ blend_weights
            weighted = weights * residual
            return float(weighted @ residual), 2 * (design.T @ weighted)

        def report_loss(blend_weights):
            value, _ = objective(blend_weights)
            return value * scale * scale

    else:
        metric = "log_loss"
        n_classes = members.shape[-1]
        classes = np.arange(n_classes) if classes is None else np.asarray(classes)
        if classes.shape != (n_classes,) or len(set(classes)) != n_classes:
            raise ValueError("classes must contain every class label once, in probability order")
        matching = y[:, None] == classes
        if not np.all(matching.sum(axis=1) == 1):
            raise ValueError("each classification target must match one supplied class label")
        true_classes = matching.argmax(axis=1)
        true_probabilities = members[np.arange(len(y)), :, true_classes]
        epsilon = np.finfo(float).eps
        design = np.maximum(true_probabilities, epsilon)

        def objective(blend_weights):
            probability = np.maximum(design @ blend_weights, epsilon)
            return float(weights @ -np.log(probability)), -(design.T @ (weights / probability))

        def report_loss(blend_weights):
            probability = np.maximum(true_probabilities @ blend_weights, epsilon)
            return float(weights @ -np.log(probability))

    learned = uniform
    if n_members > 1:
        optimized = minimize(
            objective, uniform, method="SLSQP", jac=True,
            bounds=[(0.0, 1.0)] * n_members,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if not optimized.success or not np.isfinite(optimized.x).all():
            raise RuntimeError(f"Ensemble weight optimization failed: {optimized.message}")
        learned = np.clip(optimized.x, 0, 1)
        learned /= learned.sum()

    baseline, fitted = report_loss(uniform), report_loss(learned)
    if not np.isfinite(baseline) or not np.isfinite(fitted):
        raise ValueError("the validation loss must be finite")
    if fitted > baseline:
        learned, fitted = uniform, baseline
    return EnsembleWeights(learned, metric, baseline, fitted, None if classes is None else classes.copy())


def _members(predictions):
    members = np.asarray(predictions, dtype=float)
    if members.ndim not in (2, 3) or members.shape[1] == 0 or not np.isfinite(members).all():
        raise ValueError("predictions must contain finite point predictions or class probabilities per member")
    if members.ndim == 3:
        totals = members.sum(axis=-1, keepdims=True)
        if (
            members.shape[2] < 2 or np.any((members < 0) | (members > 1))
            or not np.allclose(totals, 1, rtol=1e-5, atol=1e-7)
        ):
            raise ValueError("classification predictions must contain normalized class probabilities")
        return members / totals
    return members


def _sample_weights(sample_weight, n_rows):
    if sample_weight is None:
        return np.full(n_rows, 1 / n_rows)
    weights = np.asarray(sample_weight, dtype=float)
    if (
        weights.shape != (n_rows,) or not np.isfinite(weights).all()
        or np.any(weights < 0) or not np.any(weights > 0)
    ):
        raise ValueError("sample_weight must provide one finite nonnegative weight per row and a positive total")
    scaled = weights / weights.max()
    return scaled / scaled.sum()

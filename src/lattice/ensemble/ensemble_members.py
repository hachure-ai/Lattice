"""Inspect predictions and disagreement across a fitted Lattice ensemble."""

import os
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from scipy.special import entr
from sklearn.utils.validation import check_is_fitted

from .. import LatticeClassifier, LatticeRegressor
from .._sklearn.adaptive_batching import predict
from .._sklearn.classification_inference import align_member_scores
from .._sklearn.regression_inference import restore_member_quantiles
from .._sklearn.sklearn_utils import _num_samples, validate_data


@dataclass(frozen=True)
class ClassifierMemberPredictions:
    """Class-aligned member probabilities and per-row entropy in nats."""

    classes: np.ndarray
    probabilities: np.ndarray
    ensemble_entropy: np.ndarray
    mean_member_entropy: np.ndarray
    disagreement: np.ndarray


@dataclass(frozen=True)
class RegressorMemberPredictions:
    """Per-member means and optional quantiles, with per-row disagreement."""

    means: np.ndarray
    standard_deviation: np.ndarray
    quantiles: np.ndarray | None


def predict_ensemble_members(
    estimator: LatticeClassifier | LatticeRegressor,
    X,
    *,
    return_quantiles: bool = False,
    batch_rows: int = 256,
) -> ClassifierMemberPredictions | RegressorMemberPredictions:
    """Return predictions before the normal aggregation of ensemble members.

    Classifier probabilities have shape ``(n_rows, n_members, n_classes)``.
    The class axis follows ``classes_``. Disagreement is the entropy of the
    mean probabilities minus the mean of the member entropies. When
    ``average_logits`` is true the estimator averages member logits before the
    softmax, so averaging these probabilities does not reproduce
    ``predict_proba``; the two coincide when members are averaged on the
    probability scale (``average_logits=False``).

    Regressor means have shape ``(n_rows, n_members)`` in original target
    units. The summary uses the population standard deviation across members.
    ``return_quantiles=True`` also returns a tensor of sorted member quantiles
    with shape ``(n_rows, n_members, n_quantiles)``.

    These summaries describe variation across the fitted ensemble views. The
    estimator's prediction methods retain their own aggregation rules.
    ``batch_rows`` bounds the number of query rows processed per ensemble batch.
    """
    classification = isinstance(estimator, LatticeClassifier)
    if not classification and not isinstance(estimator, LatticeRegressor):
        raise TypeError("estimator must be a LatticeClassifier or a LatticeRegressor")
    if return_quantiles and classification:
        raise ValueError("return_quantiles is available for regression")
    if not isinstance(batch_rows, Integral) or isinstance(batch_rows, bool) or batch_rows < 1:
        raise ValueError("batch_rows must be a positive integer")

    check_is_fitted(estimator)
    if estimator._v11 is not None:
        raise NotImplementedError("Member predictions require a Lattice 1.0 checkpoint.")
    X = validate_data(estimator, X, reset=False, skip_check_array=True)
    n_rows = _num_samples(X)
    if n_rows == 0:
        raise ValueError("predict_ensemble_members requires at least one query row")
    cached = getattr(estimator, "model_kv_cache_", None) is not None
    if not cached and getattr(estimator.ensemble_generator_, "X_", None) is None:
        raise RuntimeError("Member predictions require a fitted context or KV cache")

    old_cache = estimator.model_._cache
    old_threads = torch.get_num_threads()
    if estimator.n_jobs is not None:
        cores = os.cpu_count() or 1
        jobs = estimator.n_jobs
        torch.set_num_threads(min(cores, jobs) if jobs > 0 else max(1, cores + 1 + jobs))

    predictions, quantiles = [], []
    try:
        estimator._move_cache_to_device(for_inference=True)
        encoded = estimator.X_encoder_.transform(X)
        for start in range(0, n_rows, batch_rows):
            scores, raw = _predict_chunk(
                estimator, encoded[start : start + batch_rows],
                classification, cached, return_quantiles,
            )
            predictions.append(scores)
            if raw is not None:
                quantiles.append(raw)
    finally:
        estimator.model_._cache = old_cache
        if estimator.n_jobs is not None:
            torch.set_num_threads(old_threads)

    members = np.concatenate(predictions, axis=0)
    if classification:
        entropy = entr(members.mean(axis=1, dtype=np.float64)).sum(axis=-1)
        mean_entropy = entr(members.astype(np.float64)).sum(axis=-1).mean(axis=1)
        return ClassifierMemberPredictions(
            estimator.classes_.copy(), members, entropy, mean_entropy,
            np.maximum(0, entropy - mean_entropy),
        )
    return RegressorMemberPredictions(
        members, members.std(axis=1, dtype=np.float64),
        np.concatenate(quantiles, axis=0) if return_quantiles else None,
    )


@torch.inference_mode()
def _predict_chunk(estimator, X, classification, cached, return_quantiles):
    predictions, quantiles = [], []
    generator = estimator.ensemble_generator_
    for key, values in estimator._ensemble_data(X, mode="test" if cached else "both"):
        output = predict(
            estimator,
            values[0],
            y=None if cached else values[1],
            shuffles=generator.feature_shuffles_[key] if classification and not cached else None,
            masks=estimator._ensemble_cat_masks(key),
            cache=estimator.model_kv_cache_[key] if cached else None,
            return_tensor=True,
        )
        if classification:
            aligned = align_member_scores(output, generator.class_shuffles_[key])
            if estimator.average_logits:
                aligned = torch.softmax(aligned / estimator.softmax_temperature_, dim=-1)
            probabilities = aligned / aligned.sum(dim=-1, keepdim=True)
            predictions.append(probabilities.cpu().numpy())
        else:
            restored = restore_member_quantiles(
                output, getattr(generator, "target_signs_", None),
                estimator.y_scaler_.scale_[0], estimator.y_scaler_.mean_[0],
            )
            predictions.append(restored.mean(dim=-1).cpu().numpy())
            if return_quantiles:
                quantiles.append(restored.cpu().numpy())

    scores = np.concatenate(predictions, axis=0).swapaxes(0, 1)
    raw = np.concatenate(quantiles, axis=0).swapaxes(0, 1) if return_quantiles else None
    return scores, raw

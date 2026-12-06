"""Paired bootstrap intervals for differences between model scores."""

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class PairedModelComparison:
    """Observed scores and a bootstrap distribution of candidate minus baseline."""

    baseline_score: float
    candidate_score: float
    difference: float
    confidence_interval: tuple[float, float]
    standard_error: float
    resampled_differences: np.ndarray


def paired_bootstrap_comparison(
    y_true,
    baseline_predictions,
    candidate_predictions,
    *,
    metric: Callable[..., float],
    confidence: float = 0.95,
    n_resamples: int = 1000,
    sample_weight=None,
    groups=None,
    strata=None,
    random_state=42,
) -> PairedModelComparison:
    """Estimate a percentile interval for a metric difference on held-out rows.

    Supply predictions of the same shape in the same row and class order. The
    metric receives ``(y_true, predictions)`` and, when provided, a
    ``sample_weight`` keyword argument. Zero-weight rows are excluded. Positive
    differences mean a larger metric value for the candidate.

    Resample the same indices for both estimators. By default rows are the
    independent sampling units. Use ``groups`` to resample independent groups
    and keep all rows within each sampled group together. Alternatively,
    ``strata`` preserves each stratum's sample size, for example to keep class
    counts fixed for an AUC comparison. Intervals describe evaluation-sample
    variation for the supplied predictions.
    """
    if not callable(metric):
        raise ValueError("metric must be callable")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if not isinstance(n_resamples, Integral) or isinstance(n_resamples, bool) or n_resamples < 2:
        raise ValueError("n_resamples must be an integer at least two")
    if groups is not None and strata is not None:
        raise ValueError("specify either groups or strata")

    truth = np.asarray(y_true)
    baseline = np.asarray(baseline_predictions)
    candidate = np.asarray(candidate_predictions)
    if (
        truth.ndim == 0 or baseline.ndim == 0
        or baseline.shape != candidate.shape or len(truth) != len(baseline)
    ):
        raise ValueError("predictions must have matching shapes and align with y_true")

    sampling_labels = groups if groups is not None else strata
    if sampling_labels is not None:
        sampling_labels = np.asarray(sampling_labels, dtype=object)
        if sampling_labels.shape != (len(truth),):
            raise ValueError("provide one group or stratum label per row")

    weights = None
    if sample_weight is not None:
        weights = np.asarray(sample_weight, dtype=float)
        if weights.shape != (len(truth),) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("sample_weight must contain one finite nonnegative weight per row")
        included = weights > 0
        truth, baseline = truth[included], baseline[included]
        candidate, weights = candidate[included], weights[included]
        if sampling_labels is not None:
            sampling_labels = sampling_labels[included]
    n_rows = len(truth)
    if n_rows < 2:
        raise ValueError("at least two evaluation rows with positive weight are required")

    blocks = _index_blocks(sampling_labels) if sampling_labels is not None else None
    if groups is not None and len(blocks) < 2:
        raise ValueError("grouped bootstrap requires at least two independent groups")

    def evaluate(indices):
        kwargs = {} if weights is None else {"sample_weight": weights[indices]}
        observed = truth[indices]
        scores = (
            metric(observed, baseline[indices], **kwargs),
            metric(observed, candidate[indices], **kwargs),
        )
        if any(np.ndim(score) != 0 or not np.isfinite(score) for score in scores):
            raise ValueError("metric must return a finite scalar for each evaluated sample")
        return tuple(map(float, scores))

    baseline_score, candidate_score = evaluate(np.arange(n_rows))
    rng = np.random.default_rng(random_state)
    differences = np.empty(n_resamples)
    for draw in range(n_resamples):
        if groups is not None:
            selection = rng.integers(len(blocks), size=len(blocks))
            indices = np.concatenate([blocks[index] for index in selection])
        elif strata is not None:
            indices = np.concatenate([rng.choice(block, size=len(block)) for block in blocks])
        else:
            indices = rng.integers(n_rows, size=n_rows)
        left, right = evaluate(indices)
        differences[draw] = right - left

    tail = (1 - confidence) / 2
    low, high = np.quantile(differences, [tail, 1 - tail])
    return PairedModelComparison(
        baseline_score, candidate_score, candidate_score - baseline_score,
        (float(low), float(high)), float(differences.std(ddof=1)), differences,
    )


def _index_blocks(labels):
    positions = {}
    for index, label in enumerate(labels):
        try:
            if label is None or bool(label != label):
                raise ValueError("group and stratum labels must be nonmissing")
            positions.setdefault(label, []).append(index)
        except TypeError as exc:
            raise ValueError("group and stratum labels must be nonmissing, hashable values") from exc
    return tuple(np.asarray(block, dtype=np.intp) for block in positions.values())

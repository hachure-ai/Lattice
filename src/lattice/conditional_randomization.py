"""Conditional randomization tests with a fixed predictor and supplied samplers."""

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.metrics import check_scoring
from sklearn.utils.validation import check_consistent_length, check_is_fitted


@dataclass(frozen=True)
class ConditionalRandomizationResult:
    """Observed and resampled scores with raw and Holm-adjusted p-values."""

    feature: Hashable
    observed_score: float
    null_scores: np.ndarray
    p_value: float
    adjusted_p_value: float


def conditional_randomization_test(
    estimator,
    X,
    y,
    *,
    samplers: Mapping[Hashable, Callable],
    scoring=None,
    n_resamples: int = 99,
    random_state=42,
) -> tuple[ConditionalRandomizationResult, ...]:
    """Test conditional feature relevance using held-out labeled rows.

    For each tested feature, provide a sampler taking ``(other_features, rng)``
    and returning one replacement per row. Keys are DataFrame column names or
    zero-based array indices. The sampler receives the other columns in their
    original order and a NumPy random generator. DataFrame samplers may return
    extension arrays to preserve a column's dtype, such as ``pd.Categorical``.

    The estimator and scoring rule stay fixed across all draws. ``scoring``
    follows scikit-learn's higher-is-better convention. The Monte Carlo
    p-values count null scores at least as high as the observed score, with a
    plus-one correction. Holm adjustment covers all features tested together.

    Valid p-values require exchangeable conditional draws under the null.
    Use independent evaluation rows and the correct feature distribution given
    the other columns. Results from an estimated sampler depend on its accuracy.
    """
    if not isinstance(samplers, Mapping) or not samplers or not all(map(callable, samplers.values())):
        raise ValueError("samplers must map tested features to conditional sampling functions")
    if not isinstance(n_resamples, Integral) or isinstance(n_resamples, bool) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    check_is_fitted(estimator)
    is_frame = hasattr(X, "columns") and hasattr(X, "iloc")
    table = X if is_frame else np.asarray(X)
    if table.ndim != 2 or min(table.shape) == 0:
        raise ValueError("X must be a nonempty two-dimensional table")
    y = np.asarray(y)
    check_consistent_length(table, y)

    names = tuple(table.columns) if is_frame else tuple(range(table.shape[1]))
    if len(set(names)) != len(names) or any(feature not in names for feature in samplers):
        raise ValueError("X must have unique features and contain every tested feature")
    if not is_frame and any(
        not isinstance(feature, Integral) or isinstance(feature, (bool, np.bool_))
        for feature in samplers
    ):
        raise ValueError("array features must be integer positions")

    scorer = check_scoring(estimator, scoring=scoring)

    def score(data):
        value = scorer(estimator, data, y)
        if np.ndim(value) != 0 or not np.isfinite(value):
            raise ValueError("scoring must return a finite scalar")
        return float(value)

    original_score = score(table)
    rng = np.random.default_rng(random_state)
    null_scores = []
    for feature, sampler in samplers.items():
        position = names.index(feature)
        other = [index for index in range(len(names)) if index != position]
        complement = table.iloc[:, other] if is_frame else table[:, other]
        scores = np.empty(n_resamples)
        for draw in range(n_resamples):
            sampled = sampler(complement.copy(), rng)
            values = np.asarray(sampled)
            if values.shape != (len(table),):
                raise ValueError(f"sampler for {feature!r} must return one value per row")
            if is_frame:
                modified = table.copy()
                modified[feature] = getattr(sampled, "array", sampled)
            else:
                modified = _replace_array_column(table, position, values)
            scores[draw] = score(modified)
        null_scores.append(scores)

    p_values = np.array([
        (1 + np.count_nonzero(scores >= original_score)) / (n_resamples + 1)
        for scores in null_scores
    ])
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty_like(p_values)
    weighted = p_values[order] * np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(weighted))
    return tuple(
        ConditionalRandomizationResult(feature, original_score, scores, float(raw), float(corrected))
        for feature, scores, raw, corrected in zip(samplers, null_scores, p_values, adjusted)
    )


def _replace_array_column(table, position, values):
    # Retain the observed columns' values when replacing a numeric column with
    # a different numeric dtype or replacing a categorical value in a mixed table.
    compatible = table.dtype.kind == values.dtype.kind or (
        table.dtype.kind in "biuf" and values.dtype.kind in "biuf"
    )
    dtype = np.result_type(table.dtype, values.dtype) if compatible else object
    modified = table.astype(dtype, copy=True)
    modified[:, position] = values
    return modified

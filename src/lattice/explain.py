"""Local model-agnostic explanations using feature permutations."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class ShapleyExplanation:
    """Attributions, reference scores and explained scores for the query rows."""

    values: np.ndarray
    base_values: np.ndarray
    predictions: np.ndarray


def permutation_shap_values(
    predict, X, background, *, n_permutations: int = 32, random_state=None
) -> ShapleyExplanation:
    """Estimate local Shapley values against an empirical numeric background.

    ``predict`` accepts a batch of numeric rows and returns one scalar score
    per row. For multiclass prediction, pass a callable selecting a single
    class score or probability. Each path starts at a sampled background row
    and reveals the query's features one by one in random order. Every path of
    one query is scored in a single batch of ``n_permutations * (n_features + 1)``
    rows.

    The return value contains ``values`` (one attribution per cell),
    ``base_values`` (mean background scores), and ``predictions`` (mean final
    scores). Each attribution row sums to its final score minus its base.
    """
    if (
        isinstance(n_permutations, bool) or not isinstance(n_permutations, Integral)
        or n_permutations < 1
    ):
        raise ValueError("n_permutations must be a positive integer.")
    queries = np.asarray(X, dtype=np.float64)
    reference = np.asarray(background, dtype=np.float64)
    if (
        queries.ndim != 2 or min(queries.shape) == 0 or reference.ndim != 2
        or len(reference) == 0 or reference.shape[1] != queries.shape[1]
    ):
        raise ValueError("X and background must be nonempty numeric tables with matching features.")
    if np.isinf(queries).any() or np.isinf(reference).any():
        raise ValueError("X and background must not contain infinite values.")

    rng = np.random.default_rng(random_state)
    sampled_rows = rng.integers(len(reference), size=n_permutations)
    orderings = np.stack([rng.permutation(queries.shape[1]) for _ in range(n_permutations)])
    steps = np.arange(queries.shape[1] + 1)[:, None]
    revealed = steps > np.argsort(orderings, axis=1)[:, None, :]
    backgrounds = reference[sampled_rows][:, None, :]
    values = np.zeros_like(queries)
    bases = np.zeros(len(queries))
    predictions = np.zeros(len(queries))
    for index, query in enumerate(queries):
        path = np.where(revealed, query, backgrounds).reshape(-1, queries.shape[1])
        scores = np.asarray(predict(path), dtype=np.float64)
        if scores.shape != (len(path),) or not np.isfinite(scores).all():
            raise ValueError("predict must return one finite scalar score per input row.")
        scores = scores.reshape(n_permutations, queries.shape[1] + 1)
        np.add.at(values[index], orderings, np.diff(scores, axis=1))
        bases[index] = scores[:, 0].mean()
        predictions[index] = scores[:, -1].mean()

    return ShapleyExplanation(
        values=values / n_permutations,
        base_values=bases,
        predictions=predictions,
    )

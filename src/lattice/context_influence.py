"""Measure how labeled context rows affect held-out performance."""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone
from sklearn.metrics import check_scoring
from sklearn.utils.validation import check_consistent_length


@dataclass(frozen=True)
class ContextRemoval:
    """Held-out score and score change for a single removal."""

    name: Hashable
    indices: tuple[int, ...]
    score_without: float
    influence: float


@dataclass(frozen=True)
class ContextInfluence:
    """Held-out score with the full context and results in removal order."""

    baseline_score: float
    removals: tuple[ContextRemoval, ...]


def context_influence(
    estimator,
    X_context,
    y_context,
    X_eval,
    y_eval,
    *,
    removals: Mapping[Hashable, Sequence[int]] | None = None,
    scoring=None,
) -> ContextInfluence:
    """Refit after removing context rows and score on a fixed held-out set.

    By default this evaluates every context row individually. To limit the
    number of fits or assess groups, pass a mapping from names to sequences of
    zero-based context positions. Each group is removed independently, and
    overlapping groups are allowed. Every remaining context must be valid for
    the estimator and scorer.

    ``scoring`` is a scikit-learn score name or a callable taking
    ``(estimator, X_eval, y_eval)``. By default the estimator's ``score`` is
    used. Higher scores must indicate better performance. Influence is the
    baseline score minus the score after removal, so positive values indicate
    that retaining those rows helped on the evaluation set.

    This calls ``fit`` on one fresh clone per removal and one for the full
    context. Use a fixed estimator seed to make comparisons reproducible.
    """
    X_context = X_context if hasattr(X_context, "iloc") else np.asarray(X_context)
    X_eval = X_eval if hasattr(X_eval, "iloc") else np.asarray(X_eval)
    y_context = np.asarray(y_context)
    y_eval = np.asarray(y_eval)
    check_consistent_length(X_context, y_context)
    check_consistent_length(X_eval, y_eval)
    if X_context.ndim != 2 or X_eval.ndim != 2:
        raise ValueError("Context and evaluation inputs must be two-dimensional tables")
    if len(X_context) < 2 or len(X_eval) < 1:
        raise ValueError("Provide at least two context rows and one evaluation row")
    if X_context.shape[1] == 0 or X_context.shape[1] != X_eval.shape[1]:
        raise ValueError("Context and evaluation tables must contain matching features")

    n_context = len(X_context)
    if removals is None:
        groups = [(row, (row,)) for row in range(n_context)]
    else:
        if not isinstance(removals, Mapping) or not removals:
            raise ValueError("removals must map names to groups of context positions")
        groups = []
        for name, rows in removals.items():
            try:
                positions = tuple(rows)
            except TypeError as exc:
                raise ValueError(f"removal {name!r} must contain a sequence of context positions") from exc
            valid_positions = all(
                isinstance(row, Integral) and not isinstance(row, (bool, np.bool_))
                and 0 <= row < n_context for row in positions
            )
            if (
                not 0 < len(positions) < n_context
                or not valid_positions
                or len(set(positions)) != len(positions)
            ):
                raise ValueError(
                    f"removal {name!r} must contain distinct context positions and leave rows for fitting"
                )
            groups.append((name, tuple(map(int, positions))))

    scorer = check_scoring(estimator, scoring=scoring)

    def fit_score(X, y):
        fitted = clone(estimator).fit(X, y)
        value = scorer(fitted, X_eval, y_eval)
        if np.ndim(value) != 0 or not np.isfinite(value):
            raise ValueError("scoring must return a finite scalar")
        return float(value)

    baseline = fit_score(X_context, y_context)
    result = []
    for name, positions in groups:
        keep = np.ones(n_context, dtype=bool)
        keep[list(positions)] = False
        subset = X_context.iloc[keep] if hasattr(X_context, "iloc") else X_context[keep]
        score_without = fit_score(subset, y_context[keep])
        result.append(ContextRemoval(name, positions, score_without, baseline - score_without))
    return ContextInfluence(baseline, tuple(result))

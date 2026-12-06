"""Model-agnostic inspection helpers for tabular estimators."""

from collections.abc import Iterable, Mapping
from numbers import Integral

import numpy as np
from sklearn.metrics import check_scoring
from sklearn.utils import Bunch, check_random_state
from sklearn.utils.validation import check_consistent_length


def grouped_permutation_importance(
    estimator, X, y, *, groups: Mapping, scoring=None, n_repeats: int = 5, random_state=None
) -> Bunch:
    """Measure how perturbing a group of columns changes a held-out score.

    ``groups`` maps group names to DataFrame column labels or zero-based array
    column indices. Every column in a group is shuffled with the same row
    permutation, preserving relationships within that group. Group scores are
    compared with the fitted estimator's original score on ``X``. Results are
    returned in mapping order with a baseline and mean, standard deviation,
    and raw score drops for each group. Groups may overlap.
    """
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must map at least one name to a sequence of columns.")
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, Integral) or n_repeats < 1:
        raise ValueError("n_repeats must be a positive integer.")
    is_frame = hasattr(X, "columns") and hasattr(X, "iloc")
    data = X if is_frame else np.asarray(X)
    if data.ndim != 2 or data.shape[0] == 0:
        raise ValueError("X must be a nonempty two-dimensional table.")
    check_consistent_length(data, y)
    if is_frame and not data.columns.is_unique:
        raise ValueError("X must have unique column labels.")

    positions = []
    for columns in groups.values():
        if isinstance(columns, (str, bytes)) or not isinstance(columns, Iterable):
            raise ValueError("Each group must contain a sequence of column labels or indices.")
        columns = list(columns)
        if not columns or len(set(columns)) != len(columns):
            raise ValueError("Each group must contain at least one column and no duplicates.")
        if is_frame:
            indices = data.columns.get_indexer(columns)
            if (indices < 0).any():
                raise ValueError("Each group column label must be present in X.")
        else:
            if any(
                isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < data.shape[1]
                for i in columns
            ):
                raise ValueError("Array group columns must be valid zero-based integer indices.")
            indices = np.asarray(columns, dtype=int)
        positions.append(indices)

    scorer = check_scoring(estimator, scoring=scoring)
    baseline = float(scorer(estimator, data, y))
    rng = check_random_state(random_state)
    permutations = [rng.permutation(data.shape[0]) for _ in range(n_repeats)]
    importances = np.empty((len(positions), n_repeats))
    for group, indices in enumerate(positions):
        shuffled = data.copy()
        for repeat, permutation in enumerate(permutations):
            if is_frame:
                for index in indices:
                    shuffled[data.columns[index]] = data.iloc[permutation, index].array
            else:
                shuffled[:, indices] = data[np.ix_(permutation, indices)]
            importances[group, repeat] = baseline - scorer(estimator, shuffled, y)

    return Bunch(
        group_names=tuple(groups),
        baseline_score=baseline,
        importances=importances,
        importances_mean=importances.mean(axis=1),
        importances_std=importances.std(axis=1),
    )

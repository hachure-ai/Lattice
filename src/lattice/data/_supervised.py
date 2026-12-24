"""Check the boundaries between features, targets and row metadata."""

import numpy as np
from sklearn.utils.validation import check_consistent_length


def check_rows(*arrays, unique=False):
    """Check lengths and positional alignment of all indexed inputs."""
    check_consistent_length(*arrays)
    indices = [v.index for v in arrays if hasattr(getattr(v, "index", None), "equals")]
    if any(not index.equals(indices[0]) for index in indices):
        raise ValueError("Input indices must match in order.")
    if unique and len(indices) > 1 and not indices[0].is_unique:
        raise ValueError("Use unique row indices for paired inputs.")


def _buffers(table):
    # Inspect DataFrame columns individually. Converting a mixed DataFrame
    # to one array can allocate a copy and hide a shared numeric column.
    if isinstance(table, np.ndarray):
        yield table
    elif hasattr(table, "columns") and hasattr(table, "iloc"):
        for _, column in table.items():
            yield column.to_numpy(copy=False)
    elif hasattr(table, "to_numpy"):
        yield table.to_numpy(copy=False)


def check_target_overlap(X, y):
    """Catch direct aliases and copied target columns with matching names.

    Derived features and renamed copies still require a separate leakage audit.
    Disjoint slices of a common backing array are allowed.
    """
    message = "Keep target columns out of X."
    if X is y:
        raise ValueError(message)
    if hasattr(X, "columns") and hasattr(y, "iloc"):
        targets = y if hasattr(y, "columns") else y.to_frame(name=y.name)
        if not X.columns.is_unique or not targets.columns.is_unique:
            raise ValueError("Feature names and target names must each be unique.")
        for key in X.columns.intersection(targets.columns):
            if X[key].astype(object).equals(targets[key].astype(object)):
                raise ValueError(message)
    targets = tuple(_buffers(y))
    for feature in _buffers(X):
        if any(np.shares_memory(feature, target) for target in targets):
            raise ValueError(message)

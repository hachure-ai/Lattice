"""Class-balanced selection of distinct training rows."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/728c8180d57bb0fc22886045f31a03d593eb3739/src/tabkit/selection.py

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import _safe_indexing, check_random_state
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_is_fitted

from ..data._labels import label_vector
from ..data._supervised import check_rows, check_target_overlap


def _training_labels(X, y):
    check_rows(X, y, unique=True)
    check_target_overlap(X, y)
    if len(np.shape(X)) != 2 or not np.shape(X)[1]:
        raise ValueError("Supply a two-dimensional training table with at least one feature.")
    if hasattr(X, "columns") and not X.columns.is_unique:
        raise ValueError("Training feature names must be unique.")
    if np.ma.is_masked(X):
        raise ValueError("Masked training features must not be used as observations.")
    labels = label_vector(y)
    if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
        raise ValueError("Supply finite classification labels.")
    if len(unique_labels(labels)) < 2:
        raise ValueError("Classification needs at least two classes.")
    return labels


def _check_query(model, X):
    if np.ma.is_masked(X):
        raise ValueError("Masked query features must not be used as observations.")
    shape = np.shape(X)
    if len(shape) != 2 or shape[1] != model.n_features_in_:
        raise ValueError("Query features must match the training width.")
    if hasattr(X, "columns") and hasattr(model, "feature_names_in_"):
        if not np.array_equal(X.columns, model.feature_names_in_):
            raise ValueError("Query columns must match training columns in order.")


def _probabilities(estimator, X, classes, **kwargs):
    """Check each prediction before any class weighting or averaging."""
    fitted = label_vector(estimator.classes_, name="fitted classes")
    if len(fitted) != len(classes) or set(fitted) != set(classes):
        raise ValueError("Fitted classes must match the context.")
    raw = estimator.predict_proba(X, **kwargs)
    check_rows(X, raw, unique=True)
    if np.ma.is_masked(raw) or np.iscomplexobj(raw):
        raise ValueError("Expected observed, real probabilities.")
    if hasattr(raw, "columns"):
        if not raw.columns.is_unique or set(raw.columns) != set(classes):
            raise ValueError("Probability columns must match the fitted classes.")
        order = raw.columns.get_indexer(classes)
        if (order < 0).any():
            raise ValueError("Probability columns must match the fitted class types.")
        raw = raw.iloc[:, order]
    values = np.asarray(raw, dtype=float)
    if (values.shape != (len(X), len(classes)) or not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1)) or not np.allclose(values.sum(axis=1), 1.0)):
        raise ValueError("Expected finite, normalized probabilities in class order.")
    if hasattr(raw, "columns") or np.array_equal(fitted, classes):
        return values
    positions = {label: i for i, label in enumerate(fitted)}
    return values[:, [positions[label] for label in classes]]


def _support_rows(X, rows):
    """Keep only observed categories, including when X is a fold slice."""
    support = _safe_indexing(X, rows)
    if not hasattr(support, "shape"):
        support = np.asarray(support)
    if hasattr(support, "iloc"):
        for name in support.select_dtypes(include="category"):
            support[name] = support[name].cat.remove_unused_categories()
    return support


def _quotas(counts, budget):
    # Settle small classes first, sharing the remaining slots equally.
    quota = counts.copy()
    for i, k in enumerate(np.argsort(counts, kind="stable")):
        share, extra = divmod(budget, len(counts) - i)
        if counts[k] > share:
            available = np.flatnonzero(counts > share)
            quota[available] = share
            quota[available[:extra]] += 1
            break
        budget -= int(counts[k])
    return quota


class BalancedContext(BaseEstimator):
    """Select up to max_rows real training rows without replacement.

    Share the budget equally across classes, redistributing unused slots
    from small classes. Ties follow sorted class order. Call fit inside
    each training fold, then select to obtain sorted positional indices.
    """

    def __init__(self, max_rows: int = 512, *, random_state=42):
        self.max_rows = max_rows
        self.random_state = random_state

    def _draw(self, ids, counts, *, synthesize=False):
        if (isinstance(self.max_rows, bool) or not isinstance(self.max_rows, Integral)
                or self.max_rows < len(counts)):
            raise ValueError("max_rows must be an integer allowing at least one row per class.")
        rng = check_random_state(self.random_state)
        budget = min(int(self.max_rows), len(ids))
        if synthesize:
            share, extra = divmod(budget, len(counts))
            quota = np.full_like(counts, share)
            # Use a real example for each remainder slot whenever possible.
            quota[np.argsort(counts <= share, kind="stable")[:extra]] += 1
        else:
            quota = _quotas(counts, budget)
        pools = np.split(np.argsort(ids, kind="stable"), np.cumsum(counts)[:-1])
        selected = [
            pool if size >= len(pool) else rng.choice(pool, size=size, replace=False)
            for pool, size in zip(pools, quota)
        ]
        return np.sort(np.concatenate(selected)), quota

    def fit(self, X, y):
        """Freeze a real-row selection using training labels alone."""
        self.__dict__.pop("context_indices_", None)
        labels = _training_labels(X, y)
        _, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
        self.context_indices_, _ = self._draw(ids, counts)
        return self

    def select(self) -> np.ndarray:
        """Return a copy of the selected positions in the training table."""
        check_is_fitted(self, "context_indices_")
        return self.context_indices_.copy()

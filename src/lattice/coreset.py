"""Select representative labeled context rows from numeric embeddings."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.utils.multiclass import unique_labels


@dataclass(frozen=True)
class ContextCoreset:
    """Selected input positions and each row's distance to a representative."""

    indices: np.ndarray
    nearest_indices: np.ndarray
    distances: np.ndarray

    @property
    def covering_radius(self) -> float:
        """Largest distance between an input row and its representative."""
        return float(self.distances.max())


def select_representative_context(embeddings, *, max_rows: int, labels=None) -> ContextCoreset:
    """Select a fixed-size subset by farthest-first traversal in Euclidean space.

    Pass one numeric embedding per training row. For comparable distances use
    scaled features or a representation suited to the data. Start with the row
    nearest each group's centroid and repeatedly add the row farthest from its
    nearest representative. With ``labels``, seed one representative per class
    and measure distances within that class. Otherwise use a single group.

    The budget is shared across groups and must cover all supplied classes.
    Ties use input order. The selected indices are returned in input order,
    alongside the nearest selected position and distance for every input row.
    No pairwise distance matrix is materialized.
    """
    if not isinstance(max_rows, Integral) or isinstance(max_rows, bool) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    points = np.asarray(embeddings, dtype=float)
    if points.ndim != 2 or min(points.shape) == 0 or not np.isfinite(points).all():
        raise ValueError("embeddings must be a nonempty matrix of finite values")

    n_rows = len(points)
    if labels is None:
        membership = np.zeros(n_rows, dtype=np.intp)
        groups = [np.arange(n_rows)]
    else:
        labels = np.asarray(labels)
        if labels.shape != (n_rows,):
            raise ValueError("labels must contain one class per row")
        unique_labels(labels)
        _, membership, counts = np.unique(labels, return_inverse=True, return_counts=True)
        groups = np.split(np.argsort(membership, kind="stable"), np.cumsum(counts)[:-1])
    if max_rows < len(groups):
        raise ValueError("max_rows must leave at least one representative for each class")
    if max_rows >= n_rows:
        indices = np.arange(n_rows)
        return ContextCoreset(indices, indices.copy(), np.zeros(n_rows))

    scale = float(np.max(np.abs(points))) or 1.0
    points = points / scale
    nearest = np.empty(n_rows, dtype=np.intp)
    squared = np.full(n_rows, np.inf)
    selected = np.zeros(n_rows, dtype=bool)

    def add_representative(row):
        indices = groups[membership[row]]
        differences = points[indices] - points[row]
        distances = np.einsum("ij,ij->i", differences, differences)
        improved = distances < squared[indices]
        updates = indices[improved]
        squared[updates] = distances[improved]
        nearest[updates] = row
        selected[row] = True

    for indices in groups:
        subset = points[indices]
        centered = subset - subset.mean(axis=0)
        best = np.einsum("ij,ij->i", centered, centered).argmin()
        add_representative(indices[best])
    for _ in range(max_rows - len(groups)):
        row = np.argmax(np.where(selected, -1, squared))
        add_representative(row)

    indices = np.flatnonzero(selected)
    nearest[indices] = indices
    return ContextCoreset(indices, nearest, np.sqrt(squared) * scale)

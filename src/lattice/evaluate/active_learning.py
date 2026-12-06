"""Select unlabeled rows for annotation using fitted tabular predictors."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.special import xlogy
from sklearn.utils.validation import check_consistent_length


@dataclass(frozen=True)
class QueryBatch:
    """Selected row indices, pool-wide uncertainty, and scores at selection time."""

    indices: np.ndarray
    uncertainty: np.ndarray
    selection_scores: np.ndarray


def _choose(uncertainty, n_queries, embeddings, diversity_weight):
    size = len(uncertainty)
    if isinstance(n_queries, bool) or not isinstance(n_queries, Integral) or not 1 <= n_queries <= size:
        raise ValueError("n_queries must be a positive integer no larger than the pool.")
    weight = float(diversity_weight)
    if not 0 <= weight <= 1:
        raise ValueError("diversity_weight must be between 0 and 1.")
    if weight == 0:
        indices = np.argsort(-uncertainty, kind="stable")[:n_queries]
        return QueryBatch(indices, uncertainty, uncertainty[indices])

    points = np.asarray(embeddings, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != size or points.shape[1] == 0 or not np.isfinite(points).all():
        raise ValueError("Supply one nonempty finite embedding per pool row for diverse selection.")
    points = points / max(np.finfo(np.float64).tiny, np.abs(points).max())
    indices = np.empty(n_queries, dtype=np.int64)
    scores = np.empty(n_queries)
    chosen = np.zeros(size, dtype=bool)
    nearest = np.full(size, np.inf)
    scale = 0.0
    selection = uncertainty
    for step in range(n_queries):
        index = np.argmax(np.where(chosen, -np.inf, selection))
        indices[step] = index
        scores[step] = selection[index]
        chosen[index] = True
        squared_distance = np.square(points - points[index]).sum(axis=1)
        nearest = np.minimum(nearest, squared_distance)
        if step == 0:
            scale = nearest.max()
        diversity = np.sqrt(nearest / scale) if scale else np.zeros_like(nearest)
        selection = (1 - weight) * uncertainty + weight * diversity
    return QueryBatch(indices, uncertainty, scores)


def select_classification_queries(
    classifier, X, *, n_queries: int, strategy: str = "entropy", embeddings=None, diversity_weight: float = 0,
) -> QueryBatch:
    """Rank an unlabeled pool by normalized entropy, margin, or least confidence.

    Positive diversity weight interpolates uncertainty with distance to the
    nearest selected row, using separate numeric embeddings. The first row
    anchors selection at maximum uncertainty; ties follow pool order.
    """
    probabilities = np.asarray(classifier.predict_proba(X), dtype=np.float64)
    check_consistent_length(X, probabilities)
    if (
        probabilities.ndim != 2 or probabilities.shape[1] < 2
        or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(axis=1), 1.0)
    ):
        raise ValueError("The classifier must produce normalized probabilities for at least two classes.")
    if strategy == "entropy":
        uncertainty = -xlogy(probabilities, probabilities).sum(axis=1) / np.log(probabilities.shape[1])
    elif strategy == "margin":
        leaders = np.partition(probabilities, -2, axis=1)[:, -2:]
        uncertainty = 1 - (leaders[:, 1] - leaders[:, 0])
    elif strategy == "least_confidence":
        uncertainty = (1 - probabilities.max(axis=1)) / (1 - 1 / probabilities.shape[1])
    else:
        raise ValueError("strategy must be 'entropy', 'margin', or 'least_confidence'.")
    return _choose(np.clip(uncertainty, 0, 1), n_queries, embeddings, diversity_weight)


def select_regression_queries(
    regressor, X, *, n_queries: int, interval=(0.1, 0.9), embeddings=None, diversity_weight: float = 0,
) -> QueryBatch:
    """Select rows with wide predicted quantile intervals, optionally spreading the batch."""
    alphas = np.asarray(interval, dtype=np.float64)
    if alphas.shape != (2,) or not 0 < alphas[0] < alphas[1] < 1:
        raise ValueError("interval must contain two increasing quantile levels in (0, 1).")
    bounds = np.asarray(regressor.predict(X, output_type="quantiles", alphas=alphas.tolist()), dtype=np.float64)
    check_consistent_length(X, bounds)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or not np.isfinite(bounds).all():
        raise ValueError("The regressor must produce one finite interval per pool row.")
    if (bounds[:, 0] > bounds[:, 1]).any():
        raise ValueError("Predicted lower bounds must not exceed their upper bounds.")
    scaled = bounds / max(np.finfo(np.float64).tiny, np.abs(bounds).max(initial=0))
    widths = scaled[:, 1] - scaled[:, 0]
    scale = widths.max(initial=0)
    uncertainty = widths / scale if scale else widths
    return _choose(uncertainty, n_queries, embeddings, diversity_weight)

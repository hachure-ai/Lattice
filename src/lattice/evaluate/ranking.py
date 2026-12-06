"""Pairwise learning to rank with a fitted Lattice classifier."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeClassifier


def _query_rows(query_ids, n_rows: int):
    ids = np.asarray(query_ids, dtype=object)
    if ids.shape != (n_rows,):
        raise ValueError("Supply one query ID per item.")
    groups = {}
    for row, key in enumerate(ids):
        if not isinstance(key, (Integral, str)):
            raise ValueError("Query IDs must be integers or strings.")
        groups.setdefault(key, []).append(row)
    return groups.values()


def _decode_pairs(ranks, counts, ends):
    higher = np.searchsorted(ends, ranks, side="right")
    lower = ranks - (ends[higher] - counts[higher])
    return higher, lower


class PairwiseRanker(BaseEstimator):
    """Rank numeric items through predicted pairwise preferences.

    Train on feature differences between more and less relevant items from
    the same query. Tied grades contribute no preference, and the number of
    training comparisons per query is capped. At prediction time, an item's
    score is its average predicted win probability against the other items in
    that query. Sort scores descending within each query. A singleton query
    gets score 0.5. Inference evaluates every pair, in bounded-size batches.
    """

    def __init__(
        self, classifier=None, *, max_pairs_per_query: int = 64,
        pair_batch_size: int = 256, random_state=42,
    ):
        self.classifier = classifier
        self.max_pairs_per_query = max_pairs_per_query
        self.pair_batch_size = pair_batch_size
        self.random_state = random_state

    @staticmethod
    def _table(X):
        table = np.asarray(X, dtype=np.float64)
        if table.ndim != 2 or min(table.shape) == 0 or np.isinf(table).any():
            raise ValueError("X must be a nonempty numeric table without infinite values.")
        return table

    def fit(self, X, y, *, query_ids):
        """Prepare a binary context from within-query relevance comparisons."""
        for value in (self.max_pairs_per_query, self.pair_batch_size):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError("max_pairs_per_query and pair_batch_size must be positive integers.")
        table = self._table(X)
        relevance = np.asarray(y, dtype=np.float64)
        if relevance.shape != (len(table),) or not np.isfinite(relevance).all():
            raise ValueError("Supply one finite relevance grade per item.")

        rng = np.random.default_rng(self.random_state)
        preference_deltas = []
        for rows in _query_rows(query_ids, len(table)):
            sorted_rows = np.asarray(rows)[np.argsort(relevance[rows], kind="stable")]
            grades = relevance[sorted_rows]
            counts = np.searchsorted(grades, grades, side="left")
            ends = np.cumsum(counts, dtype=np.int64)
            total = ends[-1]
            if total == 0:
                continue
            ranks = np.arange(total) if total <= self.max_pairs_per_query else np.sort(
                rng.choice(total, self.max_pairs_per_query, replace=False)
            )
            higher, lower = _decode_pairs(ranks, counts, ends)
            preference_deltas.append(table[sorted_rows[higher]] - table[sorted_rows[lower]])
        if not preference_deltas:
            raise ValueError("Training needs at least one query with unequal relevance grades.")

        deltas = np.concatenate(preference_deltas)
        classifier = LatticeClassifier(kv_cache=True) if self.classifier is None else clone(self.classifier)
        target = np.repeat([1, 0], len(deltas))
        classifier.fit(np.concatenate((deltas, -deltas)), target)
        positive = np.flatnonzero(np.asarray(classifier.classes_) == 1)
        if positive.size != 1:
            raise ValueError("The fitted classifier must expose the positive preference class.")
        self.classifier_ = classifier
        self.positive_index_ = int(positive[0])
        self.n_features_in_ = table.shape[1]
        self.n_preference_pairs_ = len(deltas)
        self.pair_batch_size_ = self.pair_batch_size
        return self

    def predict(self, X, *, query_ids) -> np.ndarray:
        """Return query-local scores in the original item order."""
        check_is_fitted(self, "classifier_")
        table = self._table(X)
        if table.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same feature count as the fitted table.")
        scores = np.full(len(table), 0.5)
        for group in _query_rows(query_ids, len(table)):
            if len(group) == 1:
                continue
            rows = np.asarray(group)
            counts = np.arange(len(rows))
            ends = np.cumsum(counts, dtype=np.int64)
            wins = np.zeros(len(rows))
            for start in range(0, ends[-1], self.pair_batch_size_):
                ranks = np.arange(start, min(start + self.pair_batch_size_, ends[-1]))
                higher, lower = _decode_pairs(ranks, counts, ends)
                delta = table[rows[higher]] - table[rows[lower]]
                forward, reverse = np.split(self.classifier_.predict_proba(
                    np.concatenate((delta, -delta))
                )[:, self.positive_index_], 2)
                probability = (1 + forward - reverse) / 2
                np.add.at(wins, higher, probability)
                np.add.at(wins, lower, 1 - probability)
            scores[rows] = wins / (len(rows) - 1)
        return scores

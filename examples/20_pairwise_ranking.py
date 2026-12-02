"""Learn pairwise relevance from training queries and score held-out queries."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import ndcg_score

from lattice import LatticeClassifier
from lattice.ranking import PairwiseRanker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    X = rng.normal(size=(132, 4))
    query_ids = np.repeat(np.arange(11), 12)
    relevance = 3 + X @ [1.5, -0.5, 0.3, 0.1] + rng.normal(0, 0.15, len(X))
    relevance = np.maximum(0, np.round(relevance))
    training = query_ids < 8
    classifier = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    ranker = PairwiseRanker(classifier, max_pairs_per_query=40).fit(
        X[training], relevance[training], query_ids=query_ids[training]
    )
    test_ids = query_ids[~training]
    scores = ranker.predict(X[~training], query_ids=test_ids)
    grades = relevance[~training]
    ndcg = [ndcg_score([grades[test_ids == key]], [scores[test_ids == key]], k=5)
            for key in np.unique(test_ids)]
    print(f"Training comparisons: {ranker.n_preference_pairs_}")
    print(f"Held-out queries: {len(ndcg)}, mean NDCG@5: {np.mean(ndcg):.3f}")


if __name__ == "__main__":
    main()

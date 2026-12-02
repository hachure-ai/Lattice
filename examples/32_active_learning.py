"""Choose a diverse batch of uncertain rows, then add their labels to the context."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from lattice import LatticeClassifier
from lattice.active_learning import select_classification_queries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_context, X_test, y_context, y_test = train_test_split(X, y, random_state=42, stratify=y)
    X_seen, X_pool, y_seen, y_pool = train_test_split(
        X_context, y_context, train_size=30, random_state=3, stratify=y_context,
    )
    model = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_seen, y_seen)
    before = model.score(X_test, y_test)
    embedding = StandardScaler().fit_transform(X_pool)
    batch = select_classification_queries(
        model, X_pool, n_queries=10, embeddings=embedding, diversity_weight=0.25,
    )
    X_seen = np.concatenate((X_seen, X_pool[batch.indices]))
    y_seen = np.concatenate((y_seen, y_pool[batch.indices]))
    model.fit(X_seen, y_seen)
    print(f"Selected pool indices: {batch.indices.tolist()}")
    print(f"Held-out accuracy before and after adding labels: {before:.1%}, {model.score(X_test, y_test):.1%}")


if __name__ == "__main__":
    main()

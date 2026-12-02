"""Use embeddings from a fixed labeled context in a downstream classifier."""

import argparse
from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_context, X_rest, y_context, y_rest = train_test_split(
        X, y, train_size=48, stratify=y, random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X_rest, y_rest, test_size=0.4, stratify=y_rest, random_state=42,
    )
    lattice = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_context, y_context)
    train_embeddings = lattice.get_embeddings(X_train)
    test_embeddings = lattice.get_embeddings(X_test)
    downstream = LogisticRegression(max_iter=500).fit(train_embeddings, y_train)
    print(f"Embedding width: {train_embeddings.shape[1]}")
    print(f"Held-out accuracy using embeddings: {downstream.score(test_embeddings, y_test):.1%}")


if __name__ == "__main__":
    main()

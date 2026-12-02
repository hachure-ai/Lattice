"""Predict using a nearby subset of support rows for each Iris query.

    python examples/12_local_context.py
"""

from argparse import ArgumentParser
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.retrieval import LocalContextClassifier


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    estimator = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, n_estimators=2, device="cpu", n_jobs=2
    )
    local = LocalContextClassifier(estimator, n_neighbors=32).fit(X_train, y_train)
    predictions = local.predict(X_test[:12])
    print(f"Accuracy over 12 queries: {(predictions == y_test[:12]).mean():.1%}")
    print(f"Training rows available = {len(X_train)}, retrieved per query = 32")


if __name__ == "__main__":
    main()

"""Route uncertain classifications to review using an explicit cost matrix."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.costs import CostSensitiveDecision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    classifier = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_train, y_train)
    costs = np.column_stack((1 - np.eye(3), np.full(3, 0.12)))
    costs[2, 0] = 4.0
    actions = [0, 1, 2, "review"]
    policy = CostSensitiveDecision(classifier, costs, actions=actions)
    selected = policy.predict(X_test)
    chosen_columns = np.array([actions.index(action) for action in selected])
    ordinary = classifier.predict(X_test)
    print(f"Referred to review: {np.sum(selected == 'review')} of {len(X_test)}")
    print(f"Mean realized cost, ordinary decisions: {costs[y_test, ordinary].mean():.3f}")
    print(f"Mean realized cost, review policy: {costs[y_test, chosen_columns].mean():.3f}")


if __name__ == "__main__":
    main()

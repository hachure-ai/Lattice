"""Drop groups of features and measure the selected model on held-out data."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.feature_selection import select_feature_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(9)
    X = rng.normal(size=(180, 8))
    y = (X[:, 0] + 0.8 * X[:, 1] + 0.1 * rng.normal(size=len(X)) > 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    model = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    selection = select_feature_groups(
        model, X_train, y_train, groups={"signal": [0, 1], "noise A": [2, 3, 4], "noise B": [5, 6, 7]},
        n_groups_to_select=1, cv=3, scoring="accuracy",
    )
    print(f"Removed groups: {[step.removed_group for step in selection.steps]}")
    print(f"CV accuracy: {selection.baseline_scores.mean():.1%} before, {selection.fold_scores.mean():.1%} after")
    print(f"Selected model's held-out accuracy: {selection.estimator.score(selection.transform(X_test), y_test):.1%}")


if __name__ == "__main__":
    main()

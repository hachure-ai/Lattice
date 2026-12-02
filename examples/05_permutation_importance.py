"""Rank features by the drop in held-out accuracy when each column is shuffled.

    python examples/05_permutation_importance.py

The Lattice-tiny checkpoint is downloaded on first use. Pass
``--model-path /path/to/cls.ckpt`` to use a local checkpoint.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier


def main() -> None:
    parser = ArgumentParser(description="Measure permutation importance with Lattice.")
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )
    classifier = LatticeClassifier(
        model_size="tiny",
        model_path=args.model_path,
        n_estimators=4,
        kv_cache=True,
        device="cpu",
        n_jobs=2,
    )
    classifier.fit(X_train, y_train)

    n_repeats = 10
    importance = permutation_importance(
        classifier, X_test, y_test, scoring="accuracy", n_repeats=n_repeats, random_state=42
    )

    print(f"Held-out accuracy: {classifier.score(X_test, y_test):.1%}")
    print(f"Accuracy drop after shuffling (percentage points, over {n_repeats} repeats)")
    print(f"{'Feature':<22} {'Mean drop':>10} {'Std. dev.':>10}")
    for index in np.argsort(-importance.importances_mean, kind="stable"):
        name = iris.feature_names[index]
        mean = 100 * importance.importances_mean[index]
        std = 100 * importance.importances_std[index]
        print(f"{name:<22} {mean:10.2f} {std:10.2f}")


if __name__ == "__main__":
    main()

"""Inspect the joint importance of the petal and sepal feature groups.

    python examples/11_grouped_permutation_importance.py
"""

from argparse import ArgumentParser
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.inspection import grouped_permutation_importance


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    classifier = LatticeClassifier(
        model_size="tiny",
        model_path=args.model_path,
        n_estimators=4,
        kv_cache=True,
        device="cpu",
        n_jobs=2,
    ).fit(X_train, y_train)
    result = grouped_permutation_importance(
        classifier,
        X_test,
        y_test,
        groups={"petal": [2, 3], "sepal": [0, 1]},
        scoring="accuracy",
        n_repeats=10,
        random_state=42,
    )
    print(f"Held-out accuracy: {result.baseline_score:.1%}")
    for name, drop in zip(result.group_names, result.importances_mean):
        print(f"{name}: {100 * drop:.2f} percentage points")


if __name__ == "__main__":
    main()

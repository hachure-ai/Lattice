"""Inspect average and individual responses as a numeric feature varies."""

import argparse
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.effects import partial_dependence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=42, stratify=y)
    classifier = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_train, y_train)

    def virginica_probability(rows):
        return classifier.predict_proba(rows)[:, 2]

    result = partial_dependence(
        virginica_probability, X_test, features=[2], grid_resolution=6, return_ice=True
    )
    print("Petal length (cm), mean class-2 probability, first-row probability")
    for value, mean, first in zip(result.grid_values[0], result.average, result.individual[0]):
        print(f"{value:.2f}, {mean:.3f}, {first:.3f}")


if __name__ == "__main__":
    main()

"""Explain a single Iris class score with observed rows as the background.

    python examples/17_local_shapley_values.py
"""

from argparse import ArgumentParser
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.explain import permutation_shap_values


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    iris = load_iris()
    X_train, X_test, y_train, _ = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )
    classifier = LatticeClassifier(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    ).fit(X_train, y_train)
    class_index = 2

    def score(rows):
        return classifier.decision_function(rows)[:, class_index]

    result = permutation_shap_values(
        score, X_test[:1], X_train, n_permutations=16, random_state=42
    )
    print(f"Class {classifier.classes_[class_index]}: baseline {result.base_values[0]:.3f}, score {result.predictions[0]:.3f}")
    for name, contribution in zip(iris.feature_names, result.values[0]):
        print(f"{name}: {contribution:+.3f}")


if __name__ == "__main__":
    main()

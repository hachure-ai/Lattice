"""Pool probabilities from classifiers fitted on separate labeled contexts."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.ensembles import FittedClassifierEnsemble


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    X_left, X_right, y_left, y_right = train_test_split(X_train, y_train, random_state=3, stratify=y_train)

    def fit_context(rows, labels):
        return LatticeClassifier(
            model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
            n_estimators=2, kv_cache=True,
        ).fit(rows, labels)

    left = fit_context(X_left, y_left)
    right = fit_context(X_right, y_right)
    pool = FittedClassifierEnsemble([left, right], weights=[1, 1])
    for name, model in (("Left context", left), ("Right context", right), ("Ensemble", pool)):
        print(f"{name} held-out accuracy: {np.mean(model.predict(X_test) == y_test):.1%}")


if __name__ == "__main__":
    main()

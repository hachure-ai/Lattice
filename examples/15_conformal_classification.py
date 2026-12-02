"""Return calibrated class sets instead of only a single label.

    python examples/15_conformal_classification.py
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.prediction_sets import ConformalClassifier


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    X, y = load_iris(return_X_y=True)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.5, random_state=42, stratify=y_holdout
    )
    classifier = LatticeClassifier(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    ).fit(X_train, y_train)
    calibrated = ConformalClassifier(classifier, coverage=0.9).calibrate(X_cal, y_cal)
    sets = calibrated.predict_sets(X_test)
    coverage = np.mean([label in labels for label, labels in zip(y_test, sets)])
    print(f"Target coverage = {calibrated.coverage_:.1%}, test coverage = {coverage:.1%}")
    print(f"Mean set size = {np.mean([len(labels) for labels in sets]):.2f}")


if __name__ == "__main__":
    main()

"""Predict a severity level and its upper quantile using an ordinal classifier."""

import argparse

import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.ordinal import OrdinalClassifier

LEVELS = ["low", "medium", "high", "critical"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    rng = np.random.default_rng(17)
    features = rng.normal(size=(200, 4))
    severity = features[:, 0] - 0.7 * features[:, 1] + rng.normal(scale=0.25, size=len(features))
    target = np.asarray(LEVELS)[np.digitize(severity, [-0.7, 0, 0.7])]
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=17, stratify=target,
    )

    base = LatticeClassifier(
        device="cpu", n_jobs=2, n_estimators=2, random_state=17, kv_cache=True, model_path=args.model_path,
    )
    classifier = OrdinalClassifier(base, class_order=LEVELS).fit(X_train, y_train)
    median = classifier.predict_quantile(X_test)
    upper = classifier.predict_quantile(X_test, q=0.9)
    positions = {label: rank for rank, label in enumerate(classifier.classes_)}
    error = mean_absolute_error([positions[label] for label in y_test], [positions[label] for label in median])
    print(f"Median prediction mean absolute rank error = {error:.3f}")
    for actual, midpoint, upper_level in zip(y_test[:8], median[:8], upper[:8]):
        print(f"Observed {actual:8s}  median {midpoint:8s}  90th percentile {upper_level}")


if __name__ == "__main__":
    main()

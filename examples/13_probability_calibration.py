"""Fit a multiclass temperature on separate labeled calibration rows.

    python examples/13_probability_calibration.py
"""

from argparse import ArgumentParser
from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.calibration import TemperatureScaledClassifier


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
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
    calibrated = TemperatureScaledClassifier(classifier).calibrate(X_cal, y_cal)
    original = log_loss(y_test, classifier.predict_proba(X_test), labels=classifier.classes_)
    adjusted = log_loss(y_test, calibrated.predict_proba(X_test), labels=calibrated.classes_)
    print(f"Fitted temperature = {calibrated.temperature_:.3f}")
    print(f"Test log loss before = {original:.3f}, after = {adjusted:.3f}")


if __name__ == "__main__":
    main()

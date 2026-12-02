"""Calibrate when a Lattice classifier should abstain on held-out data."""

import argparse
from pathlib import Path

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.abstention import calibrate_abstention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_digits(return_X_y=True)
    X_fit, X_held_out, y_fit, y_held_out = train_test_split(
        X, y, train_size=550, stratify=y, random_state=42,
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_held_out, y_held_out, stratify=y_held_out, test_size=0.5, random_state=42,
    )
    model = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_fit, y_fit)
    selected = calibrate_abstention(model, X_cal, y_cal, max_error=0.03)
    summary = selected.calibration
    if summary.threshold is None:
        print("No threshold met the calibration error target.")
    else:
        print(f"Threshold: {summary.threshold:.2f}, error upper bound: {summary.error_upper_bound:.2%}")
    prediction = selected.predict_with_abstention(X_test)
    accepted = prediction.accepted
    print(f"Held-out coverage: {accepted.mean():.1%}")
    print(f"Held-out error with all predictions: {(model.predict(X_test) != y_test).mean():.1%}")
    if accepted.any():
        error = (prediction.labels[accepted] != y_test[accepted]).mean()
        print(f"Held-out error among accepted predictions: {error:.1%}")


if __name__ == "__main__":
    main()

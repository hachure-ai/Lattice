"""Inspect multiclass calibration and proper scores on held-out data."""

import argparse
from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.reliability import classification_calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    model = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_train, y_train)
    report = classification_calibration(y_test, model.predict_proba(X_test), classes=model.classes_, n_bins=5)
    print(f"ECE {report.expected_calibration_error:.3f}, MCE {report.maximum_calibration_error:.3f}")
    print(f"Multiclass Brier score {report.brier_score:.3f}, log loss {report.log_loss:.3f}")
    for index in report.bin_counts.nonzero()[0]:
        print(f"Bin {index + 1}: {report.bin_counts[index]} rows, "
              f"confidence {report.bin_confidence[index]:.3f}, accuracy {report.bin_accuracy[index]:.3f}")


if __name__ == "__main__":
    main()

"""Compare overall and subgroup regression error on held-out rows."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.slices import evaluate_slices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    diabetes = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        diabetes.data, diabetes.target, random_state=42,
    )
    bmi = diabetes.feature_names.index("bmi")
    cutoff = np.median(X_train[:, bmi])
    model = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_train, y_train)
    report = evaluate_slices(
        y_test,
        model.predict(X_test),
        slices={
            "BMI at/below training median": X_test[:, bmi] <= cutoff,
            "BMI above training median": X_test[:, bmi] > cutoff,
        },
        metrics={"MAE": mean_absolute_error, "R2": r2_score},
    )
    for name, entry in {"Overall": report.overall, **report.by_slice}.items():
        print(f"{name} (n={entry.n_samples}): MAE={entry.scores['MAE']:.1f}, R2={entry.scores['R2']:.2f}")


if __name__ == "__main__":
    main()

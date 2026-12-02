"""Compare Lattice and Ridge on exactly the same held-out rows."""

import argparse
from pathlib import Path

from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.model_comparison import paired_bootstrap_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    ridge = Ridge(alpha=0.05).fit(X_train, y_train)
    lattice = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_train, y_train)
    report = paired_bootstrap_comparison(
        y_test, ridge.predict(X_test), lattice.predict(X_test), metric=mean_absolute_error,
    )
    lo, hi = report.confidence_interval
    print(f"Held-out MAE: Ridge={report.baseline_score:.2f}, Lattice={report.candidate_score:.2f}")
    print(f"MAE difference (Lattice minus Ridge): {report.difference:+.2f}, 95% interval [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()

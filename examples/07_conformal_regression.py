"""Calibrate regression prediction intervals on independent labeled rows.

    python examples/07_conformal_regression.py
"""

from argparse import ArgumentParser
from pathlib import Path

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.conformal import ConformalRegressor


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local regression checkpoint.")
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.4, random_state=42
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.5, random_state=42
    )
    regressor = LatticeRegressor(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    ).fit(X_train, y_train)
    calibrated = ConformalRegressor(regressor, coverage=0.9).calibrate(X_cal, y_cal)
    lower, upper = calibrated.predict_interval(X_test).T
    coverage = ((lower <= y_test) & (y_test <= upper)).mean()

    print(f"Target coverage = {calibrated.coverage_:.1%}")
    print(f"Observed test coverage = {coverage:.1%}")
    print(f"Mean test interval width = {(upper - lower).mean():.1f}")


if __name__ == "__main__":
    main()

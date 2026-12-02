"""Predict incident counts for different observation periods."""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.counts import CountRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    rng = np.random.default_rng(62)
    X = rng.normal(size=(220, 4))
    exposure = rng.uniform(1, 10, size=len(X))
    daily_rate = np.exp(-0.4 + 0.5 * X[:, 0] - 0.35 * X[:, 1])
    count = rng.poisson(exposure * daily_rate * rng.gamma(3, 1 / 3, size=len(X)))
    X_train, X_test, count_train, count_test, exp_train, exp_test = train_test_split(
        X, count, exposure, random_state=62,
    )

    base = LatticeRegressor(
        model_path=args.model_path, device="cpu", n_jobs=2, n_estimators=2, kv_cache=True, random_state=62,
    )
    estimator = CountRegressor(base).fit(X_train, count_train, exposure=exp_train)
    estimator.calibrate_dispersion(X_test[:25], count_test[:25], exposure=exp_test[:25])
    query = X_test[25:30]
    mean = estimator.predict(query, exposure=7)
    interval = estimator.predict_interval(query, coverage=0.9, exposure=7)
    print(f"Calibrated dispersion = {estimator.dispersion_:.3f}")
    for estimate, (lower, upper) in zip(mean, interval):
        print(f"Seven-day expected count {estimate:.2f}, 90% interval [{lower:.0f}, {upper:.0f}]")


if __name__ == "__main__":
    main()

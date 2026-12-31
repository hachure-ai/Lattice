"""Estimate a threshold probability and an interval from a regression mixture."""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.prediction.mixture import predict_mixture_distribution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    rng = np.random.default_rng(64)
    X = rng.normal(size=(150, 4))
    y = 100 + 4 * X[:, 0] - 3 * X[:, 1] + rng.normal(scale=1.75, size=len(X))
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=64)
    regressor = LatticeRegressor(
        model_version="1.0", model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2, kv_cache=True, random_state=64,
    ).fit(X_train, y_train)

    distribution = predict_mixture_distribution(regressor, X_test[:5])
    exceeds = distribution.exceedance_probability(100)
    intervals = distribution.quantile([0.05, 0.95])
    for probability, (lo, hi) in zip(exceeds, intervals):
        print(f"P(target > 100) = {probability:.2f}, 90% interval [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()

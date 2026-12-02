"""Fit a log-transformed regressor and predict on the original target scale."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.target_transform import TargetTransformedRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    X = rng.normal(size=(240, 4))
    y = np.exp(X[:, 0] - 0.35 * X[:, 1] + rng.normal(0, 0.45, len(X)))
    regressor = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    model = TargetTransformedRegressor(regressor, transform="log1p").fit(X[:180], y[:180])
    X_test = X[180:]
    medians = model.predict(X_test)
    means = model.predict(X_test, output_type="mean")
    lower, upper = model.predict(X_test, output_type="quantiles", alphas=[0.1, 0.9]).T
    coverage = np.mean((lower <= y[180:]) & (y[180:] <= upper))
    print(f"First held-out row: median {medians[0]:.3f}, approximate mean {means[0]:.3f}")
    print(f"Observed 10%-90% interval coverage: {coverage:.1%}")


if __name__ == "__main__":
    main()

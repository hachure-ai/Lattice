"""Predict two continuous targets and their marginal prediction quantiles."""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.multioutput import MultiTargetRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    rng = np.random.default_rng(24)
    X = rng.normal(size=(160, 4))
    price = 20 + 3 * X[:, 0] - X[:, 2] + rng.normal(scale=0.5, size=len(X))
    duration = 5.5 - X[:, 1] + 0.4 * X[:, 2] ** 2 + rng.normal(scale=0.2, size=len(X))
    X_train, X_test, y_train, _ = train_test_split(X, np.column_stack([price, duration]), random_state=24)
    y_train[::5, 0] = np.nan
    y_train[::7, 1] = np.nan

    model = LatticeRegressor(
        model_path=args.model_path, device="cpu", n_jobs=2, n_estimators=2, kv_cache=True, random_state=24,
    )
    regressor = MultiTargetRegressor(model, missing="drop").fit(X_train, y_train)
    outputs = regressor.predict(X_test[:5], output_type=["mean", "quantiles"], alphas=[0.1, 0.9])
    print(f"Observed target counts {regressor.n_observed_.tolist()}")
    for target, name in enumerate(("price", "duration")):
        estimates = [
            f"{mean:.2f} [{lower:.2f}, {upper:.2f}]"
            for mean, (lower, upper) in zip(outputs["mean"][:, target], outputs["quantiles"][:, target])
        ]
        print(f"{name} means and 10th/90th percentiles: {', '.join(estimates)}")


if __name__ == "__main__":
    main()

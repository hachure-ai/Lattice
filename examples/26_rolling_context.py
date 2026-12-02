"""Refresh a regression context after observing labels from a new regime."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.rolling import RollingContextRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    X = rng.normal(size=(146, 2))
    old_targets = 2 * X[:96, 0] + rng.normal(0, 0.1, 96)
    new_targets = -2 * X[96:, 0] + rng.normal(0, 0.1, 50)

    regressor = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    model = RollingContextRegressor(regressor, window_size=64).fit(X[:96], old_targets)
    X_test, y_test = X[128:], new_targets[32:]
    before = np.abs(model.predict(X_test) - y_test).mean()
    model.update(X[96:128], new_targets[:32])
    after = np.abs(model.predict(X_test) - y_test).mean()
    print(f"Context rows after update: {model.context_size_}")
    print(f"Held-out MAE before and after observing the new regime: {before:.3f}, {after:.3f}")


if __name__ == "__main__":
    main()

"""Project a Lattice regression surface onto two monotonic directions."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.monotonic import MonotoneConstraint, MonotonePredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(33)
    X = rng.uniform(-1, 1, (160, 2))
    y = X[:, 0] - X[:, 1] + 0.8 * np.sin(5 * X[:, 0]) + 0.6 * np.cos(3 * X[:, 1])
    estimator = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X, y)
    grid = np.linspace(-1, 1, 7)
    constrained = MonotonePredictor(
        estimator.predict,
        constraints={0: MonotoneConstraint(grid), 1: MonotoneConstraint(grid, direction=-1)},
    )
    axis = np.linspace(-1.2, 1.2, 25)
    for index, direction in [(0, 1), (1, -1)]:
        query = np.zeros((len(axis), 2))
        query[:, index] = axis
        before = np.count_nonzero(direction * np.diff(estimator.predict(query)) < -1e-8)
        after = np.count_nonzero(direction * np.diff(constrained.predict(query)) < -1e-8)
        print(f"Feature {index}: {before} monotonicity violations before, {after} after")


if __name__ == "__main__":
    main()

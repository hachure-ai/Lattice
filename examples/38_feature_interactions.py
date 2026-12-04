"""Measure feature interactions in a regression model with a product term."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.interactions import feature_interactions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(24)
    X = rng.uniform(-2, 2, (152, 3))
    y = 3 * X[:, 0] * X[:, 1] + 0.6 * X[:, 2]
    model = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X[:120], y[:120])
    pairs = [(0, 1), (0, 2), (1, 2)]
    for result in feature_interactions(model.predict, X[120:], pairs=pairs, max_rows=20):
        print(
            f"{result.features}: H^2={result.h_squared:.3f}, "
            f"interaction RMS={result.interaction_rms:.3f}"
        )


if __name__ == "__main__":
    main()

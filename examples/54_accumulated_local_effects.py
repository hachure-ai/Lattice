"""Inspect local model effects when two input features are correlated."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.ale import accumulated_local_effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(25)
    first = rng.uniform(-2, 2, 230)
    second = first + rng.normal(0, 0.2, len(first))
    X = np.column_stack((first, second))
    y = 2 * first + first * second + rng.normal(0, 0.15, len(first))
    model = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X[:160], y[:160])

    profile = accumulated_local_effects(model.predict, X[160:], feature=0, n_bins=6)
    for edge, count, effect in zip(profile.bin_edges[1:], profile.bin_counts, profile.effects[1:]):
        print(f"Ending at {edge:+.2f} (n={count:2d}): centered effect {effect:+.3f}")


if __name__ == "__main__":
    main()

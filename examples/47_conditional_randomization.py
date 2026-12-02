"""Test held-out feature relevance under known synthetic conditional distributions."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.conditional_randomization import conditional_randomization_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(65)
    control = rng.normal(size=156)
    signal = 0.65 * control + rng.normal(size=len(control))
    noise = rng.normal(size=len(control))
    X = np.column_stack([signal, control, noise])
    y = 2 * signal + 0.5 * control + rng.normal(0, 0.4, len(control))
    model = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X[:100], y[:100])
    results = conditional_randomization_test(
        model, X[100:], y[100:],
        samplers={
            0: lambda other, rng: 0.65 * other[:, 0] + rng.normal(size=len(other)),
            2: lambda other, rng: rng.normal(size=len(other)),
        },
        n_resamples=39, scoring="neg_mean_squared_error",
    )
    for result in results:
        print(f"Feature {result.feature}: p={result.p_value:.3f}, adjusted p={result.adjusted_p_value:.3f}")


if __name__ == "__main__":
    main()

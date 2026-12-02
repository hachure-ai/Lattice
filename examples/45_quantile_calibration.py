"""Recalibrate regression quantiles to a labeled sample from a new population."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.quantile_calibration import PITCalibratedRegressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(40)
    X = rng.uniform(-2, 2, (500, 2))
    y = 1.5 * X[:, 0] + 0.4 * X[:, 1] + rng.normal(0, 0.35, len(X))
    y[120:] += 0.25
    base = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X[:120], y[:120])
    calibrated = PITCalibratedRegressor(base).calibrate(X[120:310], y[120:310])

    levels = [0.1, 0.5, 0.9]
    before = base.predict(X[310:], output_type="quantiles", alphas=levels)
    after = calibrated.predict_quantiles(X[310:], levels)
    observed = y[310:]
    for i, level in enumerate(levels):
        print(
            f"Level {level:.0%}: fraction of targets below predicted quantile "
            f"{(observed <= before[:, i]).mean():.1%} before, "
            f"{(observed <= after[:, i]).mean():.1%} after"
        )


if __name__ == "__main__":
    main()

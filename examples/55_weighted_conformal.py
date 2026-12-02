"""Calibrate coverage when deployment inputs follow a different distribution."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.weighted_conformal import WeightedConformalRegressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(31)
    train = rng.uniform(size=120)
    calibration = rng.uniform(size=500)
    deployment = rng.beta(6, 1, size=400)

    def targets(x):
        return 2 * x + (0.2 + 1.5 * x) * rng.normal(size=len(x))

    base = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(train[:, None], targets(train))
    y_cal, y_test = targets(calibration), targets(deployment)
    for name, weight in [("Unweighted", lambda x: 1.0), ("Density-ratio weighted", lambda x: 6 * x**5)]:
        model = WeightedConformalRegressor(base, coverage=0.9)
        model.calibrate(calibration[:, None], y_cal, weights=weight(calibration))
        interval = model.predict_interval(deployment[:, None], weights=weight(deployment))
        coverage = ((y_test >= interval[:, 0]) & (y_test <= interval[:, 1])).mean()
        print(f"{name}: coverage={coverage:.1%}, mean width={np.diff(interval, axis=1).mean():.2f}")


if __name__ == "__main__":
    main()

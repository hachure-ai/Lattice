"""Use conditional quantiles to find outliers in a numeric table."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.anomaly import ConditionalAnomalyDetector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(14)
    driver = rng.uniform(-2, 2, 165)
    response = 1.4 * driver + rng.normal(0, 0.2, len(driver))
    table = np.column_stack((driver, response, rng.normal(size=len(driver))))
    X_train, X_cal, X_test = table[:110], table[110:150], table[150:].copy()
    X_test[-3:, 1] += 4.0

    regressor = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2, n_estimators=2,
        kv_cache=True,
    )
    detector = ConditionalAnomalyDetector(regressor, features=[1]).fit(X_train)
    detector.calibrate(X_cal, contamination=0.1)
    labels = detector.predict(X_test)
    print(f"Flagged planted outliers: {(labels[-3:] == -1).sum()} of 3")
    print(f"Flagged typical test rows: {(labels[:-3] == -1).sum()} of {len(labels) - 3}")


if __name__ == "__main__":
    main()

"""Forecast a univariate series with a known seasonal covariate.

    python examples/09_time_series_forecast.py
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.forecast import LatticeForecaster


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local regression checkpoint.")
    args = parser.parse_args()

    time = np.arange(96)
    phase = 2 * np.pi * time / 7
    covariates = np.column_stack((np.sin(phase), np.cos(phase)))
    y = 0.03 * time + covariates[:, 0] + 0.3 * covariates[:, 1]
    cutoff = 84
    horizon = len(y) - cutoff
    regressor = LatticeRegressor(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    )
    model = LatticeForecaster(lags=(1, 7, 14), max_horizon=horizon, regressor=regressor)
    model.fit(y[:cutoff], known_covariates=covariates[:cutoff])
    forecast = model.predict(horizon, known_covariates=covariates[cutoff:])
    intervals = model.predict(horizon, known_covariates=covariates[cutoff:], quantiles=[0.1, 0.9])
    print(f"Forecast {horizon} steps, MAE {(np.abs(y[cutoff:] - forecast)).mean():.3f}")
    print(f"Point and quantile predictions for step 1: {forecast[0]:.3f}, {intervals[0].tolist()}")


if __name__ == "__main__":
    main()

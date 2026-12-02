"""Backtest a Lattice regression forecast using known calendar features."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, clone

from lattice import LatticeRegressor
from lattice.backtest import rolling_origin_backtest


class CalendarForecaster(BaseEstimator):
    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, y, *, known_covariates):
        self.model_ = clone(self.regressor).fit(known_covariates, y)
        return self

    def predict(self, horizon, *, known_covariates):
        return self.model_.predict(known_covariates[:horizon])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(40)
    phase = 2 * np.pi * np.arange(120) / 7
    calendar = np.column_stack([np.sin(phase), np.cos(phase)])
    demand = 20 + 3 * calendar[:, 0] + 2 * calendar[:, 1] + rng.normal(0, 0.4, len(calendar))
    model = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    report = rolling_origin_backtest(
        CalendarForecaster(model), demand, known_covariates=calendar,
        initial_window=48, window=48, horizon=4, gap=1, step=12,
    )
    print(f"Completed {len(report.origins)} forecast origins")
    for horizon, mae, rmse in zip(report.horizons, report.mae_by_horizon, report.rmse_by_horizon):
        print(f"Horizon {horizon}: MAE={mae:.3f}, RMSE={rmse:.3f}")


if __name__ == "__main__":
    main()

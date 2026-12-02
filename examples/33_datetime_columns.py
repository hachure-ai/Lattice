"""Predict a synthetic weekly cycle from an encoded timestamp and a numeric feature."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline

from lattice import LatticeRegressor
from lattice.temporal import DateTimeColumnEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(14)
    time = pd.date_range("2024-01-01", periods=128, freq="D", tz="UTC")
    signal = rng.normal(size=len(time))
    X = pd.DataFrame({"timestamp": time, "signal": signal})
    y = np.sin(2 * np.pi * time.dayofweek.to_numpy() / 7) + 0.3 * signal
    regressor = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    pipeline = make_pipeline(DateTimeColumnEncoder("timestamp"), regressor).fit(X.iloc[:100], y[:100])
    predictions = pipeline.predict(X.iloc[100:])
    print(f"MAE on the final 28 days: {mean_absolute_error(y[100:], predictions):.3f}")


if __name__ == "__main__":
    main()

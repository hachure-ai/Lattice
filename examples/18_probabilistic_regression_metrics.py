"""Evaluate held-out predicted quantiles and their implied interval.

    python examples/18_probabilistic_regression_metrics.py
"""

from argparse import ArgumentParser
from pathlib import Path

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.metrics import interval_metrics, quantile_metrics


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local regression checkpoint.")
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    regressor = LatticeRegressor(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    ).fit(X_train, y_train)

    levels = [0.05, 0.5, 0.95]
    predictions = regressor.predict(X_test, output_type="quantiles", alphas=levels)
    result = quantile_metrics(y_test, predictions, levels=levels)
    interval = interval_metrics(y_test, predictions[:, [0, 2]], coverage=0.9)
    for level, loss, coverage in zip(result.levels, result.pinball_loss, result.empirical_coverage):
        print(f"{level:.0%} quantile: pinball loss {loss:.2f}, empirical coverage {coverage:.1%}")
    print(f"Crossing rate: {result.crossing_rate:.1%}")
    print(f"90% interval: observed coverage {interval.coverage:.1%}, mean width {interval.mean_width:.1f}")
    print(f"Mean interval score: {interval.mean_interval_score:.1f}")


if __name__ == "__main__":
    main()

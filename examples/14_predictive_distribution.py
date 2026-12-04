"""Use one regressor prediction for quantiles, tail probabilities, and samples.

    python examples/14_predictive_distribution.py
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes

from lattice import LatticeRegressor
from lattice.distributions import predict_distribution


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local regression checkpoint.")
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    regressor = LatticeRegressor(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    ).fit(X[:300], y[:300])
    distribution = predict_distribution(regressor, X[300:303])
    threshold = float(np.median(y[:300]))
    print(f"Quantiles (10%, 50%, 90%):\n{distribution.quantile([0.1, 0.5, 0.9])}")
    print(f"Probability above {threshold:.1f}: {distribution.exceedance_probability(threshold)}")
    print(f"Five independent marginal draws per row:\n{distribution.sample(5, random_state=42)}")


if __name__ == "__main__":
    main()

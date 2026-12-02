"""Find feasible inputs that reach a target prediction on synthetic data."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.counterfactuals import find_counterfactuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(41)
    X = np.column_stack((rng.uniform(0, 8, (100, 2)), rng.integers(0, 2, 100)))
    y = 10 + 2 * X[:, 0] + 1.5 * X[:, 1] + 3 * X[:, 2]
    model = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X, y)
    query = np.array([1, 1, 0])
    candidates = np.array(list(product(range(1, 8), range(1, 8), [0, 1])))
    result = find_counterfactuals(
        model.predict, query, candidates,
        target=lambda prediction: prediction >= 22,
        mutable_features=[0, 1], max_changes=1, n_results=3,
    )
    print(f"Original prediction: {result.original_prediction:.2f}")
    for match in result.matches:
        print(
            f"inputs={candidates[match.index].tolist()}, prediction={match.prediction:.2f}, "
            f"changed columns={match.changed_features}"
        )


if __name__ == "__main__":
    main()

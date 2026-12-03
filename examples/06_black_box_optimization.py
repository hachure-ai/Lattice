"""Run a minimal black-box optimization loop on a fixed candidate grid.

Rank the remaining grid points by quantile-based expected improvement and
evaluate one point per iteration. In the paper's full acquisition loop
(Appendix C.6), acquisition-gradient ascent refines candidate coordinates
before the next batch is selected.

    python examples/06_black_box_optimization.py
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.optimization import expected_improvement


def objective(X: np.ndarray) -> np.ndarray:
    return (X[:, 0] - 0.37) ** 2


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local regression checkpoint.")
    args = parser.parse_args()

    X = np.array([[-0.9], [-0.55], [-0.15], [0.0], [0.2], [0.56], [0.85], [0.98]])
    y = objective(X)
    candidates = np.linspace(-0.93, 0.93, 64)[:, None]
    regressor = LatticeRegressor(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    )

    print(f"Initial best objective = {y.min():.5f}")
    for step in range(1, 4):
        regressor.fit(X, y)
        scores = expected_improvement(regressor, candidates, best_value=float(y.min()))
        index = int(np.argmax(scores))
        next_X = candidates[index:index + 1]
        X = np.concatenate((X, next_X))
        y = np.concatenate((y, objective(next_X)))
        candidates = np.delete(candidates, index, axis=0)
        print(f"Step {step}: x = {next_X[0, 0]:.3f}, best objective = {y.min():.5f}")


if __name__ == "__main__":
    main()

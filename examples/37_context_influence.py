"""Check how removing groups of labeled rows changes held-out error."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeRegressor
from lattice.context_influence import context_influence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(18)
    X = rng.uniform(-2, 2, (72, 3))
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 0.2, len(X))
    y[:4] += 9.0
    model = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    report = context_influence(
        model, X[:48], y[:48], X[48:], y[48:],
        removals={"mislabeled": range(4), "other rows": range(4, 8)},
        scoring="neg_mean_absolute_error",
    )
    print(f"Baseline MAE: {-report.baseline_score:.3f}")
    for group in sorted(report.removals, key=lambda row: abs(row.influence), reverse=True):
        print(f"Without {group.name}: MAE={-group.score_without:.3f}, influence={group.influence:+.3f}")


if __name__ == "__main__":
    main()

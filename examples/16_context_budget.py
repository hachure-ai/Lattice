"""Limit the size of a classifier's context while retaining all classes.

    python examples/16_context_budget.py
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.context import ContextBudgetClassifier


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    estimator = LatticeClassifier(
        model_size="tiny",
        model_path=args.model_path,
        n_estimators=2,
        kv_cache=True,
        device="cpu",
        n_jobs=2,
    )
    budgeted = ContextBudgetClassifier(estimator, max_rows=48).fit(X_train, y_train)
    retained = y_train[budgeted.context_indices_]
    print(f"Selected {len(retained)} of {len(X_train)} context rows")
    print(f"Class counts in selected context: {np.bincount(retained).tolist()}")
    print(f"Held-out accuracy: {budgeted.score(X_test, y_test):.1%}")


if __name__ == "__main__":
    main()

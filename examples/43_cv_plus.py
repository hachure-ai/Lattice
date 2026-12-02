"""Build CV+ intervals and measure their held-out coverage."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.cv_plus import CVPlusRegressor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    base = LatticeRegressor(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    model = CVPlusRegressor(base, n_splits=5).fit(X_train, y_train)
    interval = model.predict_interval(X_test, alpha=0.1)
    covered = (y_test >= interval[:, 0]) & (y_test <= interval[:, 1])
    print(f"Held-out coverage: {covered.mean():.1%}")
    print(f"Mean interval width: {np.diff(interval, axis=1).mean():.1f}")


if __name__ == "__main__":
    main()

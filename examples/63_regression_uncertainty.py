"""Inspect the two variance components of a fitted regression ensemble."""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.prediction.uncertainty import predict_regression_uncertainty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    rng = np.random.default_rng(63)
    X = rng.normal(size=(160, 4))
    noise = rng.normal(size=len(X)) * (0.3 + np.abs(X[:, 2]))
    y = 100 + 4 * X[:, 0] - 3 * X[:, 1] + noise
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=63)
    regressor = LatticeRegressor(
        model_version="1.0", model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2, kv_cache=True, random_state=63,
    ).fit(X_train, y_train)

    uncertainty = predict_regression_uncertainty(regressor, X_test, batch_rows=10)
    print("Row   mixture mean   within variance   between variance   total variance")
    for i in np.argsort(-uncertainty.between_member_variance)[:5]:
        print(
            f"{i:3d}   {uncertainty.mean[i]:12.3f}   {uncertainty.within_member_variance[i]:15.3f}"
            f"   {uncertainty.between_member_variance[i]:16.3f}   {uncertainty.total_variance[i]:14.3f}"
        )


if __name__ == "__main__":
    main()

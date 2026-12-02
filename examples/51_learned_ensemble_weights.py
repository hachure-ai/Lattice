"""Learn how to blend Lattice, Ridge and random forest regressors."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor
from lattice.ensemble_weights import learn_ensemble_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the regression checkpoint.")
    args = parser.parse_args()

    X, y = load_diabetes(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, random_state=7)
    models = {
        "Lattice": LatticeRegressor(
            model_size="tiny", model_path=args.model_path, device="cpu",
            n_jobs=2, n_estimators=2, kv_cache=True,
        ),
        "Ridge": Ridge(alpha=0.05),
        "Random forest": RandomForestRegressor(n_estimators=50, random_state=42),
    }
    for model in models.values():
        model.fit(X_train, y_train)

    validation = np.column_stack([model.predict(X_val) for model in models.values()])
    learned = learn_ensemble_weights(validation, y_val)
    for name, weight in zip(models, learned.weights):
        print(f"{name}: {weight:.1%}")
    test = np.column_stack([model.predict(X_test) for model in models.values()])
    uniform_rmse = np.sqrt(mean_squared_error(y_test, test.mean(axis=1)))
    fitted_rmse = np.sqrt(mean_squared_error(y_test, learned.combine(test)))
    print(f"Held-out RMSE: {uniform_rmse:.2f} uniform, {fitted_rmse:.2f} learned")


if __name__ == "__main__":
    main()

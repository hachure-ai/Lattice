"""Estimate failure risk from device histories with right-censored follow-up."""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.survival import DiscreteTimeSurvival


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    rng = np.random.default_rng(61)
    X = rng.normal(size=(180, 4))
    failure_time = rng.exponential(scale=75 * np.exp(-0.6 * X[:, 0] + 0.3 * X[:, 1]))
    monitoring_end = rng.uniform(25, 100, size=len(X))
    observed_time = np.minimum(failure_time, monitoring_end)
    event = failure_time <= monitoring_end
    X_train, X_test, t_train, t_test, e_train, e_test = train_test_split(
        X, observed_time, event, random_state=61, stratify=event,
    )

    base = LatticeClassifier(
        model_path=args.model_path, device="cpu", n_jobs=2, n_estimators=2, kv_cache=True, random_state=61,
    )
    estimator = DiscreteTimeSurvival(base, n_time_bins=5).fit(X_train, t_train, e_train)
    horizons = estimator.time_grid_[::2]
    risk = estimator.predict_event_probability(X_test[:5], horizons)
    print(f"Horizons in days {np.round(horizons, 1).tolist()}")
    print("Predicted failure probabilities for five devices")
    print(np.round(risk, 3))
    print(f"Held-out mean log likelihood = {estimator.score(X_test, t_test, e_test):.3f}")


if __name__ == "__main__":
    main()

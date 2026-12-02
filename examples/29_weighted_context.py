"""Resample a classification context to give rare labeled rows more influence."""

import argparse
from pathlib import Path

import numpy as np

from lattice import LatticeClassifier
from lattice.weighted_context import fit_weighted_context


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    y_train = np.repeat([0, 1], [100, 24])
    X_train = rng.normal(size=(len(y_train), 2))
    X_train[:, 0] += y_train * 0.9
    X_query = rng.normal(size=(40, 2))
    classifier = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )

    sample_weight = np.where(y_train == 1, 4.0, 1.0)
    uniform = fit_weighted_context(
        classifier, X_train, y_train, sample_weight=np.ones(len(y_train)), n_draws=96, random_state=42,
    )
    weighted = fit_weighted_context(
        classifier, X_train, y_train, sample_weight=sample_weight, n_draws=96, random_state=42,
    )
    print(f"Uniform context class counts: {np.bincount(y_train[uniform.indices]).tolist()}")
    print(f"Weighted context class counts: {np.bincount(y_train[weighted.indices]).tolist()}")
    for name, result in (("Uniform", uniform), ("Weighted", weighted)):
        mean_proba = result.estimator.predict_proba(X_query)[:, 1].mean()
        print(f"{name} mean positive-class probability on the same queries: {mean_proba:.3f}")


if __name__ == "__main__":
    main()

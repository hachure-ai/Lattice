"""Inspect where a classifier's ensemble members disagree."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.ensemble.ensemble_members import predict_ensemble_members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    model = LatticeClassifier(
        model_version="1.0", model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        kv_cache=True,
    ).fit(X_train, y_train)
    # Per-view probabilities: averaging them is not predict_proba here, since
    # average_logits combines member logits before the softmax.
    result = predict_ensemble_members(model, X_test)
    predictions = model.predict(X_test)
    for row in np.argsort(-result.disagreement)[:5]:
        print(
            f"row={row:2d}  disagreement={result.disagreement[row]:.3f} nats  "
            f"prediction={predictions[row]}  target={y_test[row]}"
        )


if __name__ == "__main__":
    main()

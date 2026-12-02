"""Estimate a different class prevalence from unlabeled target rows."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss

from lattice import LatticeClassifier
from lattice.label_shift import LabelShiftClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()
    rng = np.random.default_rng(17)

    def sample(n, positive_rate):
        labels = rng.binomial(1, positive_rate, n)
        X = rng.normal(size=(n, 4))
        X[:, 0] += (2 * labels - 1) * 0.85
        return X, labels

    X_train, y_train = sample(180, 0.5)
    X_source, _ = sample(120, 0.5)
    X_target, _ = sample(180, 0.8)
    X_test, y_test = sample(180, 0.8)
    classifier = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_train, y_train)
    adapted = LabelShiftClassifier(classifier).adapt(X_source, X_target)
    before = log_loss(y_test, classifier.predict_proba(X_test), labels=classifier.classes_)
    after = log_loss(y_test, adapted.predict_proba(X_test), labels=classifier.classes_)
    print(f"Estimated positive-class prior: {adapted.source_prior_[1]:.3f} -> {adapted.target_prior_[1]:.3f}")
    print(f"Held-out target log loss before and after: {before:.3f}, {after:.3f}")


if __name__ == "__main__":
    main()

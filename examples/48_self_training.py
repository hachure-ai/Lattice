"""Use a small labeled context and an unlabeled pool for classification."""

import argparse
from pathlib import Path

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.self_training import fit_self_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, stratify=y, random_state=42)
    X_context, X_val, y_context, y_val = train_test_split(
        X_dev, y_dev, test_size=30, stratify=y_dev, random_state=5,
    )
    X_labeled, X_pool, y_labeled, _ = train_test_split(
        X_context, y_context, train_size=15, stratify=y_context, random_state=26,
    )
    model = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    report = fit_self_training(
        model, X_labeled, y_labeled, X_pool, validation=(X_val, y_val),
        threshold=0.85, batch_size=15, per_class_limit=5, max_rounds=3,
    )
    baseline = model.fit(X_labeled, y_labeled).score(X_test, y_test)
    print(f"Pseudo-labeled rows: {len(report.pseudo_labeled_indices)}, stop: {report.stop_reason}")
    print(f"Held-out accuracy: {baseline:.1%} before, {report.estimator.score(X_test, y_test):.1%} after")


if __name__ == "__main__":
    main()

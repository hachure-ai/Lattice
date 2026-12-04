"""Tune a binary decision threshold to favor recall on an imbalanced task.

    python examples/08_binary_decision_threshold.py
"""

from argparse import ArgumentParser
from pathlib import Path

from sklearn.datasets import make_classification
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.decision import BinaryDecisionThreshold


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Local classification checkpoint.")
    args = parser.parse_args()

    X, y = make_classification(
        n_samples=450, n_features=12, n_informative=6, weights=[0.9, 0.1], random_state=42
    )
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.5, stratify=y_holdout, random_state=42
    )
    classifier = LatticeClassifier(
        model_path=args.model_path,
        model_size="tiny",
        n_estimators=2,
        device="cpu",
        n_jobs=2,
        kv_cache=True,
    ).fit(X_train, y_train)
    baseline = BinaryDecisionThreshold(classifier)
    tuned = BinaryDecisionThreshold(classifier).tune(X_val, y_val, beta=2)

    for policy in (baseline, tuned):
        labels = policy.predict(X_test)
        precision = precision_score(y_test, labels, zero_division=0)
        recall = recall_score(y_test, labels)
        f2 = fbeta_score(y_test, labels, beta=2)
        print(f"Threshold {policy.threshold:.3f}, precision {precision:.3f}, recall {recall:.3f}, F2 {f2:.3f}")


if __name__ == "__main__":
    main()

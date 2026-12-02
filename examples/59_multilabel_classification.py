"""Predict multiple topic tags independently for each row."""

import argparse

from sklearn.datasets import make_multilabel_classification
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.multilabel import MultilabelClassifier

LABELS = ("news", "sports", "technology")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    X, y = make_multilabel_classification(
        n_samples=200, n_features=12, n_classes=len(LABELS), n_labels=2, random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    base = LatticeClassifier(
        device="cpu", n_jobs=2, n_estimators=2, random_state=42, kv_cache=True, model_path=args.model_path,
    )
    classifier = MultilabelClassifier(base, label_names=LABELS, threshold={"technology": 0.45}).fit(X_train, y_train)

    predictions = classifier.predict(X_test)
    print(f"Micro F1 = {f1_score(y_test, predictions, average='micro'):.3f}")
    for labels, probabilities in zip(classifier.predict_labels(X_test[:5]), classifier.predict_proba(X_test[:5])):
        scores = ", ".join(f"{name}={value:.2f}" for name, value in zip(classifier.classes_, probabilities))
        print(f"{labels} ({scores})")


if __name__ == "__main__":
    main()

"""Classify tickets using free text alongside ordinary tabular features."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.pipeline import make_pipeline

from lattice import LatticeClassifier
from lattice.text import TextColumnEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    descriptions = [
        "duplicate payment on invoice", "card payment is missing", "need the billing invoice",
        "this card was charged twice", "refund for duplicate charge", "update payment details",
        "parcel delivery is late", "where is my shipping package", "wrong delivery address",
        "shipping tracking stopped", "parcel delivered to a neighbor", "change the package address",
    ]
    labels = ["billing"] * 6 + ["delivery"] * 6
    X = pd.DataFrame({
        "description": descriptions,
        "channel": pd.Categorical(["email", "web"] * 6),
        "prior_tickets": [1, 0, 3, 0, 1, 2] * 2,
    })
    classifier = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    pipeline = make_pipeline(TextColumnEncoder("description", n_components=6), classifier).fit(X, labels)
    incoming = pd.DataFrame({
        "description": ["my invoice has two charges", "track the delayed shipping parcel"],
        "channel": pd.Categorical(["web", "email"]),
        "prior_tickets": [1, 2],
    })
    for text, label in zip(incoming["description"], pipeline.predict(incoming)):
        print(f"{text} -> {label}")


if __name__ == "__main__":
    main()

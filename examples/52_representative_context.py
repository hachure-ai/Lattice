"""Fit a classifier on a class-covering subset of its labeled context."""

import argparse
from pathlib import Path

from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from lattice import LatticeClassifier
from lattice.coreset import select_representative_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    scaled = StandardScaler().fit_transform(X_train)
    coreset = select_representative_context(scaled, max_rows=24, labels=y_train)
    model = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    )
    reduced = clone(model).fit(X_train[coreset.indices], y_train[coreset.indices])
    full = model.fit(X_train, y_train)
    print(f"Representative rows: {len(coreset.indices)} of {len(X_train)}")
    print(f"Covering radius in scaled features: {coreset.covering_radius:.2f}")
    print(f"Held-out accuracy: {reduced.score(X_test, y_test):.1%} subset, {full.score(X_test, y_test):.1%} full")


if __name__ == "__main__":
    main()

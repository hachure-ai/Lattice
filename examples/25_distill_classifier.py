"""Fit a small forest to a Lattice teacher's probabilities on transfer rows."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.distillation import distill_classifier


def batch_seconds(predict, X):
    timings = []
    for _ in range(5):
        start = perf_counter()
        predict(X)
        timings.append(perf_counter() - start)
    return median(timings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, help="Path to the classification checkpoint.")
    args = parser.parse_args()

    X, y = load_iris(return_X_y=True)
    X_train, X_extra, y_train, y_extra = train_test_split(
        X, y, test_size=0.4, random_state=42, stratify=y,
    )
    X_transfer, X_test, _, y_test = train_test_split(
        X_extra, y_extra, test_size=0.5, random_state=42, stratify=y_extra,
    )
    teacher = LatticeClassifier(
        model_size="tiny", model_path=args.model_path, device="cpu", n_jobs=2,
        n_estimators=2, kv_cache=True,
    ).fit(X_train, y_train)
    student = distill_classifier(teacher, X_transfer)
    teacher_labels = teacher.predict(X_test)
    student_labels = student.predict(X_test)
    print(f"Teacher/student agreement on held-out rows: {np.mean(teacher_labels == student_labels):.1%}")
    print(f"Teacher accuracy {np.mean(teacher_labels == y_test):.1%}, student accuracy {np.mean(student_labels == y_test):.1%}")
    print(f"Median teacher CPU batch: {1e3 * batch_seconds(teacher.predict_proba, X_test):.1f}ms")
    print(f"Median student CPU batch: {1e3 * batch_seconds(student.predict_proba, X_test):.1f}ms")


if __name__ == "__main__":
    main()

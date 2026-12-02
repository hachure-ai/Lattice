"""Predict class probabilities on CSV batches and retain the input row IDs.

Install pandas and run ``python examples/57_streamed_file_prediction.py``.
For Parquet input or output, install PyArrow and use a ``.parquet`` path.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier
from lattice.streaming import predict_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", help="Path to a local Lattice checkpoint")
    args = parser.parse_args()

    features, target = load_iris(return_X_y=True, as_frame=True)
    X_train, X_test, y_train, _ = train_test_split(features, target, random_state=7, stratify=target)
    estimator = LatticeClassifier(device="cpu", model_path=args.model_path, n_estimators=1, random_state=7)
    estimator.fit(X_train, y_train)

    with TemporaryDirectory() as directory:
        source = Path(directory) / "iris.csv"
        destination = Path(directory) / "predictions.csv"
        X_test.assign(row_id=[f"{i:04d}" for i in X_test.index]).to_csv(source, index=False)
        result = predict_file(
            estimator,
            source,
            destination,
            method="predict_proba",
            batch_size=10,
            keep_columns=["row_id"],
            read_options={"dtype": {"row_id": "string"}},
        )
        print(f"Predicted {result.n_rows} rows in {result.n_batches} batches")
        print(pd.read_csv(result.path, dtype={"row_id": "string"}).head().to_string(index=False))


if __name__ == "__main__":
    main()

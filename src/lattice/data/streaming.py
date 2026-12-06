"""Predict on batches of rows from local CSV and Parquet files."""

from __future__ import annotations

import gzip
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["FilePredictionResult", "iter_file_predictions", "predict_file"]


@dataclass(frozen=True)
class FilePredictionResult:
    """Destination, number of rows and nonempty batches, and output column order."""

    path: Path
    n_rows: int
    n_batches: int
    columns: tuple[str, ...]


def _file_format(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".parquet"):
        return "parquet"
    if name.endswith((".csv", ".csv.gz")):
        return "csv"
    raise ValueError(f"{path} must have a .csv, .csv.gz, or .parquet extension")


def _column_names(names: Sequence[str], parameter: str) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)):
        raise ValueError(f"{parameter} must be a sequence of string column names")
    result = tuple(names)
    if any(not isinstance(name, str) for name in result):
        raise ValueError(f"{parameter} must be a sequence of string column names")
    if len(set(result)) != len(result):
        raise ValueError(f"{parameter} must contain unique column names")
    return result


def _read_batches(path: Path, batch_size: int, options: dict[str, Any]) -> Iterator[pd.DataFrame]:
    if _file_format(path) == "csv":
        import pandas as pd

        if options.keys() & {"chunksize", "iterator"}:
            raise ValueError("Use batch_size to control CSV batching")
        if path.name.lower().endswith(".csv.gz"):
            options.setdefault("compression", "gzip")
        with pd.read_csv(path, chunksize=batch_size, **options) as reader:
            yield from reader
        return

    import pyarrow.parquet as pq

    with path.open("rb") as source:
        parquet = pq.ParquetFile(source, **options)
        if parquet.metadata.num_rows == 0:
            yield parquet.schema_arrow.empty_table().to_pandas()
        else:
            for batch in parquet.iter_batches(batch_size=batch_size):
                yield batch.to_pandas()


def _prediction_values(
    output: Any, estimator: Any, method: str, n_rows: int
) -> tuple[list[str], list[np.ndarray], tuple[tuple[str, tuple[int, ...]], ...]]:
    prefix = {"predict": "prediction", "predict_proba": "probability", "decision_function": "decision_score"}[method]
    is_mapping = isinstance(output, Mapping)
    items = output.items() if is_mapping else [(prefix, output)]
    names, columns, schema = [], [], []
    for name, value in items:
        values = np.asarray(value)
        if not isinstance(name, str):
            raise ValueError("Prediction output keys must be strings")
        if values.ndim not in (1, 2) or len(values) != n_rows:
            raise ValueError("Each prediction output must be a vector or matrix with one row per input row")
        schema.append((name, values.shape[1:]))
        if values.ndim == 1:
            names.append(name)
            columns.append(values)
            continue
        labels = getattr(estimator, "classes_", None) if method == "predict_proba" and not is_mapping else None
        if labels is None or len(labels) != values.shape[1]:
            labels = range(values.shape[1])
        names.extend(f"{name}_{label}" for label in labels)
        columns.extend(values.T)
    if not columns:
        raise ValueError("The estimator returned no prediction columns")
    return names, columns, tuple(schema)


def iter_file_predictions(
    estimator: Any,
    input_path: str | os.PathLike[str],
    *,
    feature_columns: Sequence[str] | None = None,
    keep_columns: Sequence[str] = (),
    prediction_columns: Sequence[str] | None = None,
    method: str = "predict",
    batch_size: int = 4096,
    read_options: Mapping[str, Any] | None = None,
    predict_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield DataFrames of predictions in file row order using a fitted estimator.

    Input supports ``.csv``, ``.csv.gz`` and ``.parquet``. Feature columns
    default to the fitted feature names in training order, or to file columns
    other than ``keep_columns``. Estimators fitted with unnamed features
    receive NumPy arrays. Retained columns such as row IDs precede predictions.

    ``method`` selects ``predict``, ``predict_proba`` or ``decision_function``.
    Vector outputs have one column. Matrix outputs use numbered columns, or
    class labels for ``predict_proba``. Mapping outputs use their keys as
    column names or prefixes. Use ``prediction_columns`` to rename the
    flattened columns or to specify the output of a file with zero rows.

    ``read_options`` goes to pandas ``read_csv`` or Arrow ``ParquetFile``.
    Specify CSV ``dtype`` for columns whose inferred type could vary by batch,
    for example string identifiers or numeric columns with missing values.
    ``predict_kwargs`` is forwarded to the estimator on every nonempty batch.
    pandas is required for all formats, and PyArrow is required for Parquet.
    """
    import pandas as pd

    if method not in ("predict", "predict_proba", "decision_function"):
        raise ValueError("method must be 'predict', 'predict_proba', or 'decision_function'")
    predict = getattr(estimator, method, None)
    if not callable(predict):
        raise TypeError(f"The estimator does not implement {method}()")
    batch_size = index(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    keep = _column_names(keep_columns, "keep_columns")
    fitted_names = getattr(estimator, "feature_names_in_", None)
    expected = feature_columns if feature_columns is not None else fitted_names
    selected = None if expected is None else _column_names(expected, "feature_columns")
    names = None if prediction_columns is None else _column_names(prediction_columns, "prediction_columns")
    if names == ():
        raise ValueError("prediction_columns must contain at least one name")
    arguments = dict(predict_kwargs or {})
    schema = None
    source = Path(input_path).expanduser()
    with closing(_read_batches(source, batch_size, dict(read_options or {}))) as batches:
        for batch in batches:
            if not batch.columns.is_unique:
                raise ValueError("Input must have unique column names")
            if selected is None:
                selected = _column_names([name for name in batch if name not in keep], "feature_columns")
            if not selected:
                raise ValueError("At least one feature column is required")
            missing = dict.fromkeys(name for name in (*selected, *keep) if name not in batch)
            if missing:
                raise ValueError(f"Input is missing columns: {', '.join(missing)}")

            if len(batch):
                features = batch.loc[:, list(selected)]
                if fitted_names is None and hasattr(estimator, "n_features_in_"):
                    features = features.to_numpy()
                output = predict(features, **arguments)
                generated, values, shapes = _prediction_values(output, estimator, method, len(batch))
                batch_schema = (tuple(generated), shapes)
                if schema is None:
                    schema = batch_schema
                elif schema != batch_schema:
                    raise ValueError("The estimator changed its prediction output schema between batches")
                if names is None:
                    names = _column_names(generated, "generated prediction columns")
                if len(names) != len(values):
                    raise ValueError(f"Expected {len(values)} prediction column names, got {len(names)}")
                predictions = pd.DataFrame(dict(zip(names, values)))
            else:
                if names is None:
                    raise ValueError("An empty input file requires explicit prediction_columns")
                predictions = pd.DataFrame(columns=list(names), dtype=float)
            if set(keep).intersection(names):
                raise ValueError("keep_columns and prediction columns must have distinct names")
            yield pd.concat([batch.loc[:, list(keep)].reset_index(drop=True), predictions], axis=1)


def predict_file(
    estimator: Any,
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    **prediction_options: Any,
) -> FilePredictionResult:
    """Stream predictions to CSV or Parquet and return file details.

    See ``iter_file_predictions`` for feature selection and prediction options.
    The output becomes visible after all batches are written successfully.
    An existing destination requires ``overwrite=True``. For Parquet output,
    the first batch establishes the schema for subsequent batches.
    """
    destination = Path(output_path).expanduser().absolute()
    output_format = _file_format(destination)
    source = Path(input_path).expanduser()
    if source.resolve() == destination.resolve() or (
        source.exists() and destination.exists() and source.samefile(destination)
    ):
        raise ValueError("input_path and output_path must refer to different files")
    if not overwrite and os.path.lexists(destination):
        raise FileExistsError(destination)
    if output_format == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

    destination.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_batches = 0, 0
    columns = None
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        with ExitStack() as stack:
            batches = stack.enter_context(closing(iter_file_predictions(estimator, source, **prediction_options)))
            writer = None
            for batch in batches:
                if output_format == "csv":
                    if writer is None:
                        if staged.name.lower().endswith(".csv.gz"):
                            writer = stack.enter_context(gzip.open(staged, "wt", encoding="utf-8", newline=""))
                        else:
                            writer = stack.enter_context(staged.open("w", encoding="utf-8", newline=""))
                    batch.to_csv(writer, header=columns is None, index=False)
                else:
                    if writer is None:
                        table = pa.Table.from_pandas(batch, preserve_index=False)
                        writer = stack.enter_context(pq.ParquetWriter(staged, table.schema))
                    else:
                        table = pa.Table.from_pandas(batch, schema=writer.schema, preserve_index=False, safe=True)
                    writer.write_table(table)
                columns = tuple(batch.columns)
                n_rows += len(batch)
                n_batches += int(len(batch) > 0)
        if columns is None:
            raise ValueError("The input did not yield a table schema")
        if overwrite:
            os.replace(staged, destination)
        else:
            os.link(staged, destination)
    return FilePredictionResult(destination, n_rows, n_batches, columns)

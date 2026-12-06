"""Infer, save, and check input expectations for pandas DataFrames."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np


ColumnKind = Literal["numeric", "categorical", "boolean", "datetime", "timedelta"]
_KINDS = {
    "i": "numeric", "u": "numeric", "f": "numeric", "b": "boolean",
    "O": "categorical", "S": "categorical", "U": "categorical",
    "M": "datetime", "m": "timedelta",
}


@dataclass(frozen=True)
class ColumnSchema:
    """Expected dtype family, missing-value policy, and optional constraints."""

    name: str | int
    kind: ColumnKind
    allow_missing: bool = True
    minimum: int | float | None = None
    maximum: int | float | None = None
    allowed_values: tuple | None = None

    def __post_init__(self):
        name = _scalar(self.name)
        if type(name) not in (str, int):
            raise ValueError("column labels must be strings or integers")
        if self.kind not in _KINDS.values() or type(self.allow_missing) is not bool:
            raise ValueError("provide a supported column kind and a boolean missing policy")
        object.__setattr__(self, "name", name)

        for attribute in ("minimum", "maximum"):
            value = getattr(self, attribute)
            if value is not None:
                value = _scalar(value)
                if self.kind != "numeric" or type(value) not in (int, float):
                    raise ValueError("numeric bounds require a numeric column and finite values")
                object.__setattr__(self, attribute, value)
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must be less than or equal to maximum")

        if self.allowed_values is not None:
            if isinstance(self.allowed_values, (str, bytes)):
                raise ValueError("allowed_values must be a sequence of scalar values")
            allowed = tuple(_scalar(value) for value in self.allowed_values)
            if len(set(allowed)) != len(allowed):
                raise ValueError("allowed_values must be unique")
            object.__setattr__(self, "allowed_values", allowed)


@dataclass(frozen=True)
class SchemaIssue:
    """One violated rule, and the number of affected rows when applicable."""

    code: str
    column: str | int | None = None
    count: int | None = None
    detail: str | None = None


@dataclass(frozen=True)
class InputSchema:
    """Ordered rules for a DataFrame schema, usable before calling a model."""

    columns: tuple[ColumnSchema, ...]

    def __post_init__(self):
        columns = tuple(self.columns)
        if not columns or any(not isinstance(column, ColumnSchema) for column in columns):
            raise ValueError("provide at least one ColumnSchema")
        if len({column.name for column in columns}) != len(columns):
            raise ValueError("column labels must be unique")
        object.__setattr__(self, "columns", columns)

    @classmethod
    def infer(
        cls,
        frame,
        *,
        closed_domains: Sequence[str | int] = (),
        observed_bounds: Sequence[str | int] = (),
    ) -> "InputSchema":
        """Infer column order, dtype family and whether missingness was observed.

        For ``closed_domains``, allow only observed categories. For
        ``observed_bounds``, capture the observed minimum and maximum of selected
        numeric columns. These options apply only to the named columns.
        """
        names = _column_names(frame)
        if len(set(names)) != len(names) or len(frame) == 0:
            raise ValueError("schema inference needs rows and unique column labels")
        closed = _selected_columns(closed_domains, names)
        bounded = _selected_columns(observed_bounds, names)
        columns = []
        for name in names:
            series = frame[name]
            observed = series.dropna()
            kind = _column_kind(series)
            if kind is None:
                raise ValueError(f"unsupported dtype for column {name!r}: {series.dtype}")
            if kind == "numeric" and not np.isfinite(observed.to_numpy(dtype=float)).all():
                raise ValueError(f"numeric reference column {name!r} contains infinite values")
            minimum, maximum = None, None
            if name in bounded:
                if kind != "numeric" or observed.empty:
                    raise ValueError(f"observed bounds need finite numeric values for column {name!r}")
                minimum, maximum = observed.min(), observed.max()
            allowed = tuple(observed.unique()) if name in closed else None
            columns.append(
                ColumnSchema(name, kind, len(observed) != len(series), minimum, maximum, allowed)
            )
        return cls(tuple(columns))

    def validate(self, frame) -> tuple[SchemaIssue, ...]:
        """Return all detected issues in the columns and their values."""
        names = _column_names(frame)
        if len(set(names)) != len(names):
            return (SchemaIssue("duplicate_columns"),)

        expected = tuple(column.name for column in self.columns)
        expected_names = set(expected)
        actual_names = set(names)
        issues = [SchemaIssue("missing_column", name) for name in expected if name not in actual_names]
        issues.extend(SchemaIssue("unexpected_column", name) for name in names if name not in expected_names)
        if not issues and names != expected:
            issues.append(SchemaIssue("column_order"))

        for column in self.columns:
            if column.name in actual_names:
                issues.extend(_validate_column(frame[column.name], column))
        return tuple(issues)

    def to_dict(self) -> dict:
        """Return a versioned representation for ``json.dumps``."""
        return {"version": 1, "columns": [asdict(column) for column in self.columns]}

    @classmethod
    def from_dict(cls, payload: Mapping) -> "InputSchema":
        """Restore a schema from its JSON-compatible representation."""
        if (
            not isinstance(payload, Mapping) or payload.get("version") != 1
            or not isinstance(payload.get("columns"), (list, tuple))
        ):
            raise ValueError("expected version 1 and a list of schema columns")
        return cls(tuple(ColumnSchema(**column) for column in payload["columns"]))


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) not in (str, int, float, bool) or (type(value) is float and not np.isfinite(value)):
        raise ValueError("schema values must be finite JSON scalars")
    return value


def _column_names(frame):
    if not hasattr(frame, "columns") or not hasattr(frame, "iloc"):
        raise TypeError("input schema validation requires a pandas DataFrame")
    names = tuple(_scalar(name) for name in frame.columns)
    if any(type(name) not in (str, int) for name in names):
        raise ValueError("column labels must be strings or integers")
    return names


def _selected_columns(selected, names):
    columns = (selected,) if isinstance(selected, str) else tuple(map(_scalar, selected))
    selected = set(columns)
    if (
        any(type(name) not in (str, int) for name in columns)
        or len(selected) != len(columns) or not selected.issubset(names)
    ):
        raise ValueError("requested constraints must name unique columns in the reference DataFrame")
    return selected


def _column_kind(series):
    return _KINDS.get(series.dtype.kind)


def _validate_column(series, column):
    issues = []

    def record(code, count):
        if count:
            issues.append(SchemaIssue(code, column.name, int(count)))

    observed = series.dropna()
    if not column.allow_missing:
        record("missing_values", len(series) - len(observed))
    kind = _column_kind(series)
    if kind != column.kind:
        issues.append(SchemaIssue("dtype", column.name, detail=f"expected {column.kind}, observed {series.dtype}"))
        return issues

    if kind == "numeric":
        finite = np.isfinite(observed.to_numpy(dtype=float))
        record("nonfinite_values", len(observed) - int(finite.sum()))
        observed = observed.iloc[finite]
        if column.minimum is not None:
            record("below_minimum", (observed < column.minimum).sum())
        if column.maximum is not None:
            record("above_maximum", (observed > column.maximum).sum())
    if column.allowed_values is not None:
        record("unknown_values", (~observed.isin(column.allowed_values)).sum())
    return issues

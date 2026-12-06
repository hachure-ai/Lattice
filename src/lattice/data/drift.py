"""Compare incoming input features with a reference table."""

from collections import Counter
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from math import fsum
from numbers import Integral
from typing import Literal

import numpy as np

try:  # pandas stays optional; array inputs work without it
    import pandas as pd
except ImportError:  # pragma: no cover - exercised only in numpy-only installs
    pd = None


@dataclass(frozen=True)
class FeatureDrift:
    """Marginal drift and missing fractions for a single feature."""

    feature: Hashable
    kind: Literal["numeric", "categorical"]
    distance: float
    reference_missing_rate: float
    current_missing_rate: float
    unseen_category_rate: float | None


def feature_drift_report(
    reference,
    current,
    *,
    categorical_features: Hashable | Iterable[Hashable] | None = None,
) -> tuple[FeatureDrift, ...]:
    """Compare two nonempty tables with the same features in the same order.

    For a pandas DataFrame, categorical features are inferred from the reference
    dtypes. Real integer and floating-point columns are numeric. For arrays,
    features default to numeric. ``categorical_features`` adds categorical
    overrides using DataFrame column labels or zero-based array indices. A
    single label or index may be passed directly instead of in a sequence.

    Numeric distances are empirical Kolmogorov–Smirnov statistics. Categorical
    distances are total variation distances. Both range from zero to one and
    use observed values only. Unseen category rate is the fraction of observed
    current values absent from the reference. Distances and categorical unseen
    rates are NaN when either table has no observed values for the feature.
    """
    is_frame = hasattr(reference, "columns")
    if is_frame != hasattr(current, "columns"):
        raise ValueError("reference and current must both be DataFrames or both arrays")

    if is_frame:
        if not reference.columns.is_unique or not current.columns.is_unique:
            raise ValueError("DataFrame column labels must be unique")
        if not reference.columns.equals(current.columns):
            raise ValueError("DataFrame columns must match in name and order")
        features = tuple(reference.columns)
    else:
        reference = np.asarray(reference, dtype=object)
        current = np.asarray(current, dtype=object)
        if reference.ndim != 2 or current.ndim != 2:
            raise ValueError("reference and current must be two-dimensional tables")
        if reference.shape[1] != current.shape[1]:
            raise ValueError("reference and current must have the same number of features")
        features = tuple(range(reference.shape[1]))

    if len(reference) == 0 or len(current) == 0 or not features:
        raise ValueError("reference and current must each contain rows and features")

    if categorical_features is None:
        categories = ()
    elif isinstance(categorical_features, (str, bytes)) or not isinstance(categorical_features, Iterable):
        categories = (categorical_features,)
    else:
        try:
            is_single_label = categorical_features in features
        except (TypeError, ValueError):
            is_single_label = False
        categories = (categorical_features,) if is_single_label else tuple(categorical_features)
    if not is_frame and any(
        not isinstance(feature, Integral) or isinstance(feature, (bool, np.bool_))
        for feature in categories
    ):
        raise ValueError("array categorical_features must be integer column indices")
    categorical = set(categories)
    if len(categorical) != len(categories) or not categorical.issubset(features):
        raise ValueError("categorical_features must contain unique, known features")

    report = []
    for index, feature in enumerate(features):
        is_categorical = feature in categorical
        if is_frame:
            reference_column = reference.iloc[:, index]
            current_column = current.iloc[:, index]
            is_categorical |= reference_column.dtype.kind not in {"i", "u", "f"}
            reference_values = reference_column.dropna().to_numpy()
            current_values = current_column.dropna().to_numpy()
        else:
            reference_values = _observed_values(reference[:, index])
            current_values = _observed_values(current[:, index])

        kind: Literal["numeric", "categorical"]
        if is_categorical:
            kind = "categorical"
            distance, unseen_rate = _categorical_drift(reference_values, current_values)
        else:
            kind = "numeric"
            distance = _numeric_drift(reference_values, current_values, feature)
            unseen_rate = None

        report.append(
            FeatureDrift(
                feature=feature,
                kind=kind,
                distance=distance,
                reference_missing_rate=(len(reference) - len(reference_values))
                / len(reference),
                current_missing_rate=(len(current) - len(current_values)) / len(current),
                unseen_category_rate=unseen_rate,
            )
        )
    return tuple(report)


def _observed_values(column):
    return [value for value in column if not _is_missing(value)]


def _is_missing(value):
    if value is None:
        return True
    if pd is not None:
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            return False
        return isinstance(missing, (bool, np.bool_)) and bool(missing)
    return isinstance(value, (float, np.floating)) and np.isnan(value)


def _numeric_drift(reference, current, feature):
    reference = _sorted_numeric(reference, feature)
    current = _sorted_numeric(current, feature)
    if len(reference) == 0 or len(current) == 0:
        return float("nan")

    support = np.unique(np.concatenate((reference, current)))
    reference_cdf = np.searchsorted(reference, support, side="right") / len(reference)
    current_cdf = np.searchsorted(current, support, side="right") / len(current)
    return float(np.max(np.abs(reference_cdf - current_cdf)))


def _sorted_numeric(values, feature):
    values = np.asarray(values)
    try:
        if values.dtype.kind == "c":
            raise ValueError("complex values are unsupported")
        if values.dtype.kind not in {"i", "u", "f"}:
            values = values.astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"numeric feature {feature!r} contains a nonnumeric value") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"numeric feature {feature!r} contains a nonfinite value")
    return np.sort(values)


def _categorical_drift(reference, current):
    if len(reference) == 0 or len(current) == 0:
        return float("nan"), float("nan")
    reference_counts = Counter(reference)
    current_counts = Counter(current)
    support = reference_counts.keys() | current_counts.keys()
    distance = 0.5 * fsum(
        abs(reference_counts[value] / len(reference) - current_counts[value] / len(current))
        for value in support
    )
    unseen_count = sum(
        count for value, count in current_counts.items() if value not in reference_counts
    )
    return distance, unseen_count / len(current)

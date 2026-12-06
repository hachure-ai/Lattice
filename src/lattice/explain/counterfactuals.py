"""Find nearby counterfactuals among user-supplied feasible candidates."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class Counterfactual:
    """A candidate position, model prediction, and its changes from the query."""

    index: int
    prediction: object
    distance: float
    changed_features: tuple[Hashable, ...]


@dataclass(frozen=True)
class CounterfactualSearch:
    """The original prediction and the closest matching candidates."""

    original_prediction: object
    already_matches: bool
    matches: tuple[Counterfactual, ...]


def find_counterfactuals(
    predict: Callable,
    query,
    candidates,
    *,
    target: Callable,
    mutable_features: Sequence[Hashable] | None = None,
    categorical_features: Sequence[Hashable] = (),
    feature_weights: Mapping[Hashable, float] | None = None,
    max_changes: int | None = None,
    n_results: int = 5,
    batch_size: int = 256,
) -> CounterfactualSearch:
    """Rank feasible candidates that achieve a desired model prediction.

    The query is a single row. DataFrames use matching columns and column labels;
    arrays use zero-based feature positions. ``predict`` returns one result per
    input row. ``target`` receives those results and returns a boolean vector,
    for example by testing a class, a probability threshold, or a target range.

    Only candidates that preserve fixed features and respect ``max_changes``
    are scored. Distance is a weighted mean of numeric differences divided by
    each feature's observed range across the query and candidates. A category
    change or a change to or from missing costs one before weighting. Use
    ``categorical_features`` to identify numeric-coded categories. Ties prefer
    fewer changes and then earlier candidate positions.

    Results are limited to the supplied candidate pool. A query that already
    passes ``target`` returns its original prediction and an empty match list.
    """
    is_frame = hasattr(candidates, "iloc") and hasattr(candidates, "columns")
    if is_frame != (hasattr(query, "iloc") and hasattr(query, "columns")):
        raise ValueError("query and candidates must both be DataFrames or both arrays")
    if is_frame:
        if not candidates.columns.is_unique or not candidates.columns.equals(query.columns):
            raise ValueError("query and candidates must have matching, unique column labels")
    else:
        candidates = np.asarray(candidates, dtype=None if isinstance(candidates, np.ndarray) else object)
        query = np.asarray(query, dtype=None if isinstance(query, np.ndarray) else object)
        if query.ndim == 1:
            query = query[None, :]
    if (
        candidates.ndim != 2 or query.ndim != 2 or len(query) != 1
        or candidates.shape[1] == 0 or candidates.shape[1] != query.shape[1]
    ):
        raise ValueError("query must contain one row and match the candidate features")
    if not callable(predict) or not callable(target):
        raise ValueError("predict and target must be callable")

    counts = [(n_results, "n_results", 1), (batch_size, "batch_size", 1)]
    if max_changes is not None:
        counts.append((max_changes, "max_changes", 0))
    for number, name, minimum in counts:
        if not isinstance(number, Integral) or isinstance(number, bool) or number < minimum:
            raise ValueError(f"{name} must be an integer at least {minimum}")

    labels = tuple(candidates.columns) if is_frame else tuple(range(candidates.shape[1]))
    mutable = (
        set(labels) if mutable_features is None else _feature_set(mutable_features, labels, is_frame)
    )
    categorical = _feature_set(categorical_features, labels, is_frame)
    weights = np.ones(len(labels))
    if feature_weights is not None:
        if not isinstance(feature_weights, Mapping):
            raise ValueError("feature_weights must map feature names to weights")
        _feature_set(feature_weights, labels, is_frame)
        weights = np.asarray([feature_weights.get(name, 1) for name in labels], dtype=float)
        if weights.shape != (len(labels),) or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("feature weights must be finite, nonnegative scalars")
        if not np.any(weights > 0):
            raise ValueError("at least one feature weight must be positive")
    weights /= weights.max()
    weights /= weights.sum()

    original, meets_target = _predict_target(predict, target, query)
    original = original[0]
    if meets_target[0]:
        return CounterfactualSearch(original, True, ())

    changes = np.empty((len(candidates), len(labels)), dtype=bool)
    distances = np.zeros(len(candidates))
    eligible = np.ones(len(candidates), dtype=bool)
    for index, feature in enumerate(labels):
        if is_frame:
            values = candidates.iloc[:, index]
            reference = query.iloc[:, index]
            missing = values.isna().to_numpy()
            origin_missing = bool(reference.isna().iat[0])
            origin = reference.iat[0]
            numeric = values.dtype.kind in {"i", "u", "f"}
            values = values.to_numpy(dtype=object)
        else:
            values = candidates[:, index]
            origin = query[0, index]
            missing = np.array([_missing(value) for value in values], dtype=bool)
            origin_missing = _missing(origin)
            numeric = _real(origin) and all(_real(value) for value in values[~missing])

        changed = ~missing if origin_missing else missing.copy()
        observed = values[~missing]
        if not origin_missing:
            changed[~missing] = observed != origin
        changes[:, index] = changed
        if feature not in mutable:
            eligible &= ~changed
            continue

        cost = changed.astype(float)
        if numeric and feature not in categorical and not origin_missing and len(observed):
            cost[~missing] = _numeric_costs(observed, origin)
        distances += weights[index] * cost

    n_changes = changes.sum(axis=1)
    eligible &= n_changes > 0
    if max_changes is not None:
        eligible &= n_changes <= max_changes
    positions = np.flatnonzero(eligible)
    order = np.lexsort((positions, n_changes[positions], distances[positions]))
    ranked = positions[order]

    matches = []
    for start in range(0, len(ranked), batch_size):
        selected = ranked[start : start + batch_size]
        rows = candidates.iloc[selected] if is_frame else candidates[selected]
        predictions, matches_target = _predict_target(predict, target, rows)
        for position in np.flatnonzero(matches_target):
            candidate = selected[position]
            prediction = predictions[position]
            features = tuple(name for name, changed in zip(labels, changes[candidate]) if changed)
            matches.append(
                Counterfactual(
                    int(candidate),
                    prediction.copy() if isinstance(prediction, np.ndarray) else prediction,
                    float(distances[candidate]),
                    features,
                )
            )
            if len(matches) == n_results:
                return CounterfactualSearch(original, False, tuple(matches))
    return CounterfactualSearch(original, False, tuple(matches))


def _feature_set(features, labels, is_frame):
    features = tuple(features)
    selected = set(features)
    if not is_frame and any(
        not isinstance(name, Integral) or isinstance(name, (bool, np.bool_)) for name in features
    ):
        raise ValueError("array features must be integer positions")
    if len(selected) != len(features) or not selected.issubset(labels):
        raise ValueError("features must be unique and match columns in the candidate table")
    return selected


def _predict_target(predict, target, rows):
    predictions = np.asarray(predict(rows))
    if predictions.ndim == 0 or len(predictions) != len(rows):
        raise ValueError("predict must return one result per row")
    matched = np.asarray(target(predictions))
    if matched.shape != (len(rows),) or matched.dtype.kind != "b":
        raise ValueError("target must return one boolean per row")
    return predictions, matched


def _real(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_))


def _missing(value):
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    return value is None


def _numeric_costs(values, origin):
    # Compute differences before casting when integer values exceed float precision.
    if isinstance(origin, Integral) and all(isinstance(value, Integral) for value in values):
        origin_int = int(origin)
        values = np.array([int(value) - origin_int for value in values], dtype=float)
        origin = 0.0
    values = np.asarray(values, dtype=float)
    origin = float(origin)
    if not np.isfinite(origin) or not np.isfinite(values).all():
        raise ValueError("numeric features must have finite observed values")
    # Rescale first to keep the observed range finite at very large magnitudes.
    magnitude = max(abs(origin), float(np.max(np.abs(values))))
    if magnitude == 0:
        return np.zeros(len(values))
    scaled = values / magnitude
    reference = origin / magnitude
    span = max(reference, float(scaled.max())) - min(reference, float(scaled.min()))
    return np.abs(scaled - reference) / span if span else np.zeros(len(values))

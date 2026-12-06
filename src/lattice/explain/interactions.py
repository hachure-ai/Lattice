"""Pairwise partial-dependence interaction scores for fitted predictors."""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class FeatureInteraction:
    """Interaction strength for one feature pair and its sample size."""

    features: tuple[Hashable, Hashable]
    h_squared: float
    interaction_rms: float
    n_rows: int


def feature_interactions(
    predict: Callable,
    X,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]],
    max_rows: int | None = 64,
    batch_size: int = 8,
    random_state=42,
) -> tuple[FeatureInteraction, ...]:
    """Estimate Friedman and Popescu's pairwise H-squared statistic.

    ``predict`` must return one finite score per row, such as a regression
    prediction or the probability of a selected class. Specify each pair by
    DataFrame column labels or zero-based array positions.

    The reference rows define both the evaluation coordinates and the
    background over which predictions are averaged. At each observed pair of
    values, subtract both centered one-feature partial dependences from the
    centered joint dependence. The RMS residual is in prediction units. Its
    square divided by the mean square of the centered joint dependence is
    ``h_squared``. It may exceed one, and is NaN for constant joint dependence.

    Work grows quadratically with the number of reference rows. If needed,
    sample ``max_rows`` rows without replacement using ``random_state``. Use
    ``max_rows=None`` to evaluate all rows. ``batch_size`` limits how many
    partial-dependence coordinates are evaluated in each call to ``predict``.
    """
    is_frame = hasattr(X, "iloc") and hasattr(X, "columns")
    data = X if is_frame else np.asarray(X)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
        raise ValueError("X must contain at least two rows and two features")
    if not callable(predict):
        raise ValueError("predict must be callable")
    if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if max_rows is not None and (
        not isinstance(max_rows, Integral) or isinstance(max_rows, bool) or max_rows < 2
    ):
        raise ValueError("max_rows must be an integer at least 2 or None")
    if is_frame and not data.columns.is_unique:
        raise ValueError("DataFrame columns must have unique labels")

    labels = tuple(data.columns) if is_frame else tuple(range(data.shape[1]))
    locations = {label: index for index, label in enumerate(labels)}
    selected = []
    seen = set()
    for pair in pairs:
        if isinstance(pair, (str, bytes)):
            raise ValueError("each pair must contain two feature names or positions")
        try:
            features = tuple(pair)
        except TypeError as exc:
            raise ValueError("each pair must contain two feature names or positions") from exc
        if len(features) != 2 or any(feature not in locations for feature in features):
            raise ValueError("each pair must contain two known features")
        if not is_frame and any(
            not isinstance(feature, Integral) or isinstance(feature, (bool, np.bool_))
            for feature in features
        ):
            raise ValueError("array feature positions must be integers")
        indices = tuple(locations[feature] for feature in features)
        key = frozenset(indices)
        if len(key) != 2 or key in seen:
            raise ValueError("each pair must contain distinct features and be supplied once")
        seen.add(key)
        selected.append(indices)
    if not selected:
        raise ValueError("provide at least one feature pair")

    if max_rows is not None and len(data) > max_rows:
        rows = np.sort(np.random.default_rng(random_state).choice(len(data), max_rows, replace=False))
        data = data.iloc[rows] if is_frame else data[rows]

    main = {}
    for first, second in selected:
        for index in (first, second):
            if index not in main:
                main[index] = _centered_dependence(predict, data, (index,), is_frame, batch_size)

    result = []
    for first, second in selected:
        joint = _centered_dependence(predict, data, (first, second), is_frame, batch_size)
        residual = joint - main[first] - main[second]
        residual_rms = float(np.linalg.norm(residual) / np.sqrt(len(data)))
        joint_rms = float(np.linalg.norm(joint) / np.sqrt(len(data)))
        h_squared = (residual_rms / joint_rms) ** 2 if joint_rms > 0 else float("nan")
        result.append(
            FeatureInteraction((labels[first], labels[second]), h_squared, residual_rms, len(data))
        )
    return tuple(result)


def _centered_dependence(predict, data, positions, is_frame, batch_size):
    n_rows = len(data)
    means = np.empty(n_rows)
    background = np.arange(n_rows)
    for start in range(0, n_rows, batch_size):
        stop = min(start + batch_size, n_rows)
        coordinates = np.repeat(np.arange(start, stop), n_rows)
        rows = np.tile(background, stop - start)
        if is_frame:
            perturbed = data.iloc[rows].copy()
            for index in positions:
                perturbed[data.columns[index]] = data.iloc[coordinates, index].array
        else:
            perturbed = data[rows]
            perturbed[:, positions] = data[coordinates[:, None], positions]
        scores = np.asarray(predict(perturbed), dtype=float)
        if scores.shape != (len(rows),) or not np.isfinite(scores).all():
            raise ValueError("predict must return one finite score per input row")
        means[start:stop] = scores.reshape(stop - start, n_rows).mean(axis=1)
    centered = means - means[0]
    return centered - centered.mean()

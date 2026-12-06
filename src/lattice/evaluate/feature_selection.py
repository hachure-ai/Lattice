"""Grouped backward feature selection with cross-validation."""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.model_selection import check_cv, cross_val_score
from sklearn.utils.validation import check_consistent_length

from .. import LatticeClassifier, LatticeRegressor


@dataclass(frozen=True)
class FeatureSelectionStep:
    """The removed feature group and the resulting validation scores."""

    removed_group: Hashable
    fold_scores: np.ndarray


@dataclass(frozen=True)
class FeatureSelectionResult:
    """Validated feature subset, fitted estimator, and the selection history."""

    estimator: object
    selected_groups: tuple[Hashable, ...]
    selected_indices: tuple[int, ...]
    feature_names: tuple[Hashable, ...]
    baseline_scores: np.ndarray
    steps: tuple[FeatureSelectionStep, ...]
    _is_frame: bool

    @property
    def selected_features(self) -> tuple[Hashable, ...]:
        return tuple(self.feature_names[index] for index in self.selected_indices)

    @property
    def fold_scores(self) -> np.ndarray:
        return self.steps[-1].fold_scores if self.steps else self.baseline_scores

    def transform(self, X):
        """Select the fitted columns from a table with the original schema."""
        table, is_frame, names = _table(X)
        if is_frame != self._is_frame or names != self.feature_names:
            raise ValueError("X must match the type, features, and order used for selection")
        return _columns(table, self.selected_indices, is_frame)


def select_feature_groups(
    estimator,
    X,
    y,
    *,
    n_groups_to_select: int,
    groups: Mapping[Hashable, Sequence[Hashable]] | None = None,
    scoring=None,
    cv=5,
    cv_groups=None,
    max_score_drop: float | None = None,
    n_jobs: int | None = None,
) -> FeatureSelectionResult:
    """Greedily remove feature groups according to mean cross-validation score.

    Use DataFrame column labels or zero-based array positions. When ``groups``
    is omitted, each feature is a group. With explicit, disjoint groups, any
    unlisted features are always retained. Supply ``cv_groups`` for the sample
    groups expected by a splitter such as ``GroupKFold``.

    At each step, score each possible single-group removal on the same folds
    and keep the best. Ties follow the supplied group order. Stop at
    ``n_groups_to_select`` or earlier if the best removal would decrease the
    mean score by more than ``max_score_drop`` from the full-feature baseline.
    The returned estimator is a fresh clone fit on all rows and the selected
    columns. Evaluate it on a separate test set to measure generalization.
    """
    data, is_frame, names = _table(X)
    y = np.asarray(y)
    check_consistent_length(data, y, cv_groups)
    if len(data) < 2:
        raise ValueError("Provide at least two observations for cross-validation")
    removable = _group_positions(groups, names, is_frame)
    if (
        not isinstance(n_groups_to_select, Integral) or isinstance(n_groups_to_select, bool)
        or not 0 <= n_groups_to_select <= len(removable)
    ):
        raise ValueError("n_groups_to_select must be between zero and the number of feature groups")

    n_features = len(names)
    n_grouped = sum(len(indices) for indices in removable.values())
    if n_groups_to_select == 0 and n_grouped == n_features:
        raise ValueError("Selection must leave at least one feature")
    if max_score_drop is not None and (not np.isfinite(max_score_drop) or max_score_drop < 0):
        raise ValueError("max_score_drop must be finite and nonnegative")

    splitter = check_cv(cv, y, classifier=is_classifier(estimator))
    folds = tuple(splitter.split(data, y, cv_groups))
    if not folds:
        raise ValueError("The cross-validation splitter returned no folds")

    def evaluate(template, values):
        scores = cross_val_score(
            template, values, y, cv=folds, scoring=scoring, n_jobs=n_jobs, error_score="raise",
        )
        if not np.isfinite(scores).all():
            raise ValueError("scoring must return finite cross-validation scores")
        return scores

    indices = tuple(range(n_features))
    baseline = evaluate(estimator, data)
    minimum_score = -np.inf if max_score_drop is None else baseline.mean() - max_score_drop
    active = list(removable)
    steps = []
    while len(active) > n_groups_to_select:
        best = None
        best_score = -np.inf
        for group in active:
            remaining = tuple(index for index in indices if index not in removable[group])
            template = _subset_estimator(estimator, remaining)
            scores = evaluate(template, _columns(data, remaining, is_frame))
            score = scores.mean()
            if best is None or score > best_score:
                best = group, remaining, scores
                best_score = score
        if best_score < minimum_score:
            break
        assert best is not None
        group, indices, scores = best
        active.remove(group)
        steps.append(FeatureSelectionStep(group, scores))

    fitted = _subset_estimator(estimator, indices).fit(_columns(data, indices, is_frame), y)
    return FeatureSelectionResult(fitted, tuple(active), indices, names, baseline, tuple(steps), is_frame)


def _table(X):
    is_frame = hasattr(X, "columns") and hasattr(X, "iloc")
    table = X if is_frame else np.asarray(X)
    if table.ndim != 2 or table.shape[1] == 0:
        raise ValueError("X must be a two-dimensional table with at least one feature")
    names = tuple(table.columns) if is_frame else tuple(range(table.shape[1]))
    if len(set(names)) != len(names):
        raise ValueError("X must have unique column names")
    return table, is_frame, names


def _columns(table, indices, is_frame):
    return table.iloc[:, list(indices)] if is_frame else table[:, indices]


def _group_positions(groups, names, is_frame):
    if groups is None:
        return {name: frozenset((index,)) for index, name in enumerate(names)}
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must map names to nonempty lists of features")

    locations = {feature: index for index, feature in enumerate(names)}
    seen = set()
    result = {}
    for name, features in groups.items():
        if isinstance(features, (str, bytes)):
            raise ValueError("each group must provide a sequence of features")
        features = tuple(features)
        if not features or any(feature not in locations for feature in features):
            raise ValueError(f"group {name!r} must contain known features")
        if not is_frame and any(
            not isinstance(feature, Integral) or isinstance(feature, (bool, np.bool_))
            for feature in features
        ):
            raise ValueError("array features must be integer positions")
        positions = frozenset(locations[feature] for feature in features)
        if len(positions) != len(features) or not seen.isdisjoint(positions):
            raise ValueError("feature groups must be disjoint with unique features")
        result[name] = positions
        seen.update(positions)
    return result


def _subset_estimator(estimator, indices):
    template = clone(estimator)
    if (
        isinstance(template, (LatticeClassifier, LatticeRegressor))
        and template.categorical_indices is not None
    ):
        categoricals = set(template.categorical_indices)
        template.set_params(categorical_indices=[i for i, index in enumerate(indices) if index in categoricals])
    return template

"""Out-of-fold predictions for single-target estimators."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/ensemble/oof.py

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import is_classifier, is_regressor
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.utils import _safe_indexing
from sklearn.utils.multiclass import unique_labels

from .._sklearn._clone import fresh_estimator
from ..data._labels import label_vector
from ..data._supervised import check_rows, check_target_overlap


@dataclass(frozen=True)
class OOFResult:
    """Predictions, held-out fold IDs, probability columns and optional full refit."""

    predictions: np.ndarray
    fold: np.ndarray
    classes: np.ndarray | None
    estimator: object | None


def _partition(cv, X, y, groups, classification, random_state):
    if isinstance(cv, Integral) and not isinstance(cv, bool):
        if groups is not None:
            cv = GroupKFold(n_splits=cv)
        else:
            splitter = StratifiedKFold if classification else KFold
            cv = splitter(n_splits=cv, shuffle=True, random_state=random_state)
    if not hasattr(cv, "split"):
        raise ValueError("cv must be a fold count or a splitter.")
    fold = np.full(len(y), -1, dtype=int)
    splits = []
    for i, pair in enumerate(cv.split(X, y, groups)):
        train, valid = pair
        if np.ma.is_masked(train) or np.ma.is_masked(valid):
            raise ValueError("Masked fold indices are ambiguous.")
        train, valid = np.array(train, copy=True), np.array(valid, copy=True)
        for rows in (train, valid):
            if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
                    or rows.min() < 0 or rows.max() >= len(y) or len(np.unique(rows)) != len(rows)):
                raise ValueError("Each split needs unique, nonempty, in-range integer positions.")
        if np.intersect1d(train, valid).size or (fold[valid] >= 0).any():
            raise ValueError("Training and validation must be disjoint with one validation per row.")
        if groups is not None and np.intersect1d(groups[train], groups[valid]).size:
            raise ValueError("A group crosses the training/validation boundary.")
        fold[valid] = i
        splits.append((train, valid))
    if (fold < 0).any():
        raise ValueError("Every row needs a held-out prediction.")
    return splits, fold


def oof_predict(estimator, X, y, *, cv=5, groups=None, random_state=42, refit=False) -> OOFResult:
    """Predict each row from a fresh model trained without its fold.

    Integer cv uses shuffled folds (stratified for classification), or
    GroupKFold when groups are supplied. Custom splitters must partition
    validation rows. Put all learned preprocessing inside the estimator.
    Use consistent scalar types for group IDs and exclude target-derived features.
    Use a separate test set to evaluate anything fitted on these predictions.
    Missing training classes get zero probability in that fold.
    """
    check_rows(X, y, groups, unique=True)
    check_target_overlap(X, y)
    classification = is_classifier(estimator)
    y = label_vector(y) if classification else np.asarray(y)
    if y.ndim != 1 or not len(y):
        raise ValueError("Provide one target per row.")
    if groups is not None:
        groups = label_vector(groups, name="groups")
    if classification:
        classes = unique_labels(y)
        columns = {label: i for i, label in enumerate(classes)}
        predictions = np.zeros((len(y), len(classes)))
    else:
        if not is_regressor(estimator) or not np.isfinite(y.astype(float)).all():
            raise ValueError("Expected a classifier or a regressor with finite targets.")
        classes = None
        predictions = np.empty(len(y))
    splits, fold = _partition(cv, X, y, groups, classification, random_state)
    for train, valid in splits:
        model = fresh_estimator(estimator)
        model.fit(_safe_indexing(X, train), y[train])
        query = _safe_indexing(X, valid)
        if classification:
            labels = np.asarray(model.classes_)
            values = np.asarray(model.predict_proba(query), dtype=float)
            if (labels.ndim != 1 or len(set(labels)) != len(labels)
                    or set(labels) != set(y[train]) or values.shape != (len(valid), len(labels))
                    or not np.isfinite(values).all() or (values < 0).any()
                    or not np.allclose(values.sum(axis=1), 1)):
                raise ValueError("Invalid class columns or probabilities.")
            predictions[np.ix_(valid, [columns[label] for label in labels])] = values
        else:
            values = np.asarray(model.predict(query), dtype=float)
            if values.shape != (len(valid),) or not np.isfinite(values).all():
                raise ValueError("Expected one finite prediction per validation row.")
            predictions[valid] = values
    fitted = fresh_estimator(estimator).fit(X, y) if refit else None
    return OOFResult(predictions, fold, classes, fitted)

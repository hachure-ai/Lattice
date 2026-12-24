"""Learn a classifier or regressor blend on shared out-of-fold predictions."""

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
from .ensemble_weights import EnsembleWeights, learn_ensemble_weights
from .ensembles import FittedClassifierEnsemble, FittedRegressorEnsemble


@dataclass(frozen=True)
class OOFEnsemble:
    """Refitted ensemble, weight diagnostics, raw member predictions and fold IDs."""

    ensemble: FittedClassifierEnsemble | FittedRegressorEnsemble
    diagnostics: EnsembleWeights
    predictions: np.ndarray
    fold: np.ndarray


def fit_oof_ensemble(estimators, X, y, *, cv=5, groups=None, random_state=42) -> OOFEnsemble:
    """Learn convex weights using a common partition and refit on all rows.

    Put learned preprocessing in each estimator. Use group IDs for related
    rows. Use consistent scalar types for group IDs. Exclude target-derived
    features. This helper assumes exchangeable rows or groups, not time series.
    Evaluate the returned ensemble on untouched test data. Its fitted loss
    reuses labels for weight selection and is optimistic.
    """
    models = tuple(estimators)
    if not models or isinstance(cv, bool) or not isinstance(cv, Integral) or cv < 2:
        raise ValueError("Supply models and at least two folds.")
    classification = all(is_classifier(m) for m in models)
    if not classification and not all(is_regressor(m) for m in models):
        raise ValueError("Use either classifiers or regressors throughout.")
    check_rows(X, y, groups, unique=True)
    check_target_overlap(X, y)
    y = label_vector(y) if classification else np.asarray(y)
    if y.ndim != 1 or not y.size:
        raise ValueError("Expected one target per row.")
    classes = unique_labels(y) if classification else None
    if not classification and not np.isfinite(y.astype(float)).all():
        raise ValueError("Regression targets must be finite.")
    if groups is not None:
        groups = label_vector(groups, name="groups")
        splitter = GroupKFold(n_splits=cv)
    else:
        kind = StratifiedKFold if classification else KFold
        splitter = kind(n_splits=cv, shuffle=True, random_state=random_state)

    shape = (len(y), len(models))
    if classification:
        shape += (len(classes),)
    predictions = np.zeros(shape)
    fold = np.empty(len(y), dtype=int)
    for i, (train, valid) in enumerate(splitter.split(X, y, groups)):
        fold[valid] = i
        for j, model in enumerate(models):
            fitted = fresh_estimator(model).fit(_safe_indexing(X, train), y[train])
            query = _safe_indexing(X, valid)
            if classification:
                member = FittedClassifierEnsemble([fitted])
                if set(member.classes_) != set(y[train]):
                    raise ValueError("Fitted classes must match the training fold.")
                columns = np.searchsorted(classes, member.classes_)
                predictions[valid[:, None], j, columns] = member.predict_proba(query)
            else:
                predictions[valid, j] = FittedRegressorEnsemble([fitted]).predict(query)
    diagnostics = learn_ensemble_weights(predictions, y, classes=classes)
    fitted = [fresh_estimator(model).fit(X, y) for model in models]
    if classification and any(set(model.classes_) != set(classes) for model in fitted):
        raise ValueError("Refitted classes must match the full target.")
    wrapper = FittedClassifierEnsemble if classification else FittedRegressorEnsemble
    return OOFEnsemble(wrapper(fitted, weights=diagnostics.weights), diagnostics, predictions, fold)

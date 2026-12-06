"""Add high-confidence pseudo-labels to a classifier's labeled context."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.base import clone
from sklearn.metrics import check_scoring
from sklearn.utils.multiclass import unique_labels


@dataclass(frozen=True)
class PseudoLabelRound:
    """Selected pool positions, predictions, and the candidate's evaluation."""

    indices: np.ndarray
    labels: np.ndarray
    confidences: np.ndarray
    validation_score: float | None
    accepted: bool


@dataclass(frozen=True)
class SelfTrainingResult:
    """The final fitted estimator and its pseudo-labeling history."""

    estimator: object
    baseline_validation_score: float | None
    rounds: tuple[PseudoLabelRound, ...]
    stop_reason: str

    @property
    def pseudo_labeled_indices(self) -> np.ndarray:
        batches = [batch.indices for batch in self.rounds if batch.accepted]
        return np.concatenate(batches) if batches else np.empty(0, dtype=np.intp)


def fit_self_training(
    estimator,
    X_labeled,
    y_labeled,
    X_unlabeled,
    *,
    threshold: float = 0.95,
    batch_size: int = 64,
    max_rounds: int = 5,
    per_class_limit: int | None = None,
    validation: tuple | None = None,
    scoring=None,
) -> SelfTrainingResult:
    """Fit on labeled rows and iteratively append confident pseudo-labels.

    Input tables may be arrays or DataFrames with the same columns in the
    same order. Labels are supplied separately from the unlabeled pool. Each
    round ranks remaining rows by maximum class probability. It selects up
    to ``batch_size`` rows above or at ``threshold``, with an optional cap
    ``per_class_limit`` on each predicted class within the round.

    If ``validation=(X_val, y_val)`` is supplied, accept the candidate fit only
    if its validation score matches or exceeds the current model's score.
    Supply a scikit-learn scorer or use the estimator's ``score``. Validation
    data participates in model selection, so evaluate on a separate test set.
    The estimator is cloned for every fit.
    """
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between zero and one")
    counts = [(batch_size, "batch_size"), (max_rounds, "max_rounds")]
    if per_class_limit is not None:
        counts.append((per_class_limit, "per_class_limit"))
    for value, name in counts:
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("the estimator must provide class probabilities")
    if scoring is not None and validation is None:
        raise ValueError("scoring requires a validation set")

    labeled = _table(X_labeled)
    unlabeled = _compatible_table(labeled, X_unlabeled)
    y = _labels(y_labeled, labeled)
    classes = unique_labels(y)
    if len(classes) < 2:
        raise ValueError("Provide labeled observations from at least two classes")
    if validation is not None:
        X_val, y_val = validation
        X_val = _compatible_table(labeled, X_val)
        y_val = _labels(y_val, X_val)
        if not np.isin(y_val, classes).all():
            raise ValueError("validation labels must be in the labeled context classes")
        scorer = check_scoring(estimator, scoring=scoring)

    def validation_score(model):
        if validation is None:
            return None
        value = scorer(model, X_val, y_val)
        if np.ndim(value) != 0 or not np.isfinite(value):
            raise ValueError("the validation scorer must return a finite scalar")
        return float(value)

    context = labeled
    fitted = clone(estimator).fit(context, y)
    baseline_score = current_score = validation_score(fitted)
    available = np.ones(len(unlabeled), dtype=bool)
    rounds = []
    stop_reason = "round_limit"
    for _ in range(max_rounds):
        if not available.any():
            break
        positions = np.flatnonzero(available)
        probability = np.asarray(fitted.predict_proba(_rows(unlabeled, positions)), dtype=float)
        fit_classes = np.asarray(fitted.classes_)
        if (
            probability.shape != (len(positions), len(classes))
            or fit_classes.shape != classes.shape or not np.isin(classes, fit_classes).all()
            or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1))
            or not np.allclose(probability.sum(axis=1), 1, rtol=1e-5, atol=1e-7)
        ):
            raise ValueError("the estimator must return normalized probabilities for the fitted classes")
        best_class = probability.argmax(axis=1)
        confidence = probability[np.arange(len(positions)), best_class]
        selected = _choose(
            best_class, confidence, threshold, batch_size, per_class_limit, len(classes),
        )
        if len(selected) == 0:
            stop_reason = "below_threshold"
            break

        indices = positions[selected]
        pseudo_labels = fit_classes[best_class[selected]]
        new_context = _append(context, _rows(unlabeled, indices))
        new_y = np.concatenate((y, pseudo_labels))
        candidate = clone(estimator).fit(new_context, new_y)
        candidate_score = validation_score(candidate)
        accepted = candidate_score is None or candidate_score >= current_score
        rounds.append(
            PseudoLabelRound(indices, pseudo_labels, confidence[selected], candidate_score, accepted)
        )
        if not accepted:
            stop_reason = "validation_declined"
            break
        available[indices] = False
        context, y, fitted, current_score = new_context, new_y, candidate, candidate_score

    if not available.any():
        stop_reason = "pool_exhausted"
    return SelfTrainingResult(fitted, baseline_score, tuple(rounds), stop_reason)


def _choose(classes, confidence, threshold, batch_size, per_class_limit, n_classes):
    eligible = np.flatnonzero(confidence >= threshold)
    ranked = eligible[np.argsort(-confidence[eligible], kind="stable")]
    if per_class_limit is None:
        return ranked[:batch_size]
    selected = []
    counts = np.zeros(n_classes, dtype=int)
    for index in ranked:
        label = classes[index]
        if counts[label] < per_class_limit:
            selected.append(index)
            counts[label] += 1
            if len(selected) == batch_size:
                break
    return np.asarray(selected, dtype=np.intp)


def _table(values):
    table = values if hasattr(values, "iloc") else np.asarray(values)
    if table.ndim != 2 or table.shape[1] == 0:
        raise ValueError("features must be a two-dimensional table with at least one column")
    return table


def _compatible_table(reference, values):
    table = _table(values)
    is_frame = hasattr(reference, "iloc")
    if (
        is_frame != hasattr(table, "iloc") or reference.shape[1] != table.shape[1]
        or (is_frame and (not reference.columns.is_unique or not reference.columns.equals(table.columns)))
    ):
        raise ValueError("labeled, unlabeled, and validation features must use the same schema")
    return table


def _labels(values, table):
    y = np.asarray(values)
    if y.shape != (len(table),) or len(y) == 0:
        raise ValueError("provide one class label per row of a nonempty table")
    return y


def _rows(table, positions):
    return table.iloc[positions] if hasattr(table, "iloc") else table[positions]


def _append(context, additional):
    if hasattr(context, "iloc"):
        from pandas import concat

        return concat((context, additional))
    return np.concatenate((context, additional), axis=0)

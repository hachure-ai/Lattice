"""Module map for the public Lattice API.

This module is pure data. It imports nothing from the package, so reading it
never pulls in ``torch`` or ``scikit-learn`` and cannot create an import
cycle.

The groups are descriptive only: every entry stays importable from the flat
path (``from lattice.calibration import ...``). Nothing here changes module
resolution, estimator behaviour, or prediction output.
"""

from __future__ import annotations

GROUPS: dict[str, tuple[str, ...]] = {
    "prediction": (
        "prediction_sets",
        "conformal",
        "weighted_conformal",
        "cv_plus",
        "quantile_calibration",
        "distributions",
        "mixture",
        "uncertainty",
        "ordinal",
        "multilabel",
        "multioutput",
        "survival",
        "counts",
        "anomaly",
    ),
    "calibration_decisions": (
        "calibration",
        "abstention",
        "decision",
        "costs",
        "reliability",
    ),
    "explain": (
        "explain",
        "inspection",
        "effects",
        "ale",
        "interactions",
        "context_influence",
        "counterfactuals",
        "conditional_randomization",
    ),
    "context": (
        "context",
        "retrieval",
        "coreset",
        "weighted_context",
        "rolling",
        "sampling",
        "impute",
    ),
    "data": (
        "schema",
        "streaming",
        "text",
        "temporal",
        "drift",
    ),
    "adapt": (
        "self_training",
        "finetuning",
        "distillation",
        "label_shift",
        "target_transform",
        "monotonic",
    ),
    "evaluate": (
        "metrics",
        "slices",
        "model_comparison",
        "backtest",
        "forecast",
        "feature_selection",
        "ranking",
        "optimization",
        "active_learning",
    ),
    "ensemble": (
        "ensembles",
        "ensemble_members",
        "ensemble_weights",
    ),
}

GROUP_SUMMARIES: dict[str, str] = {
    "prediction": "Distributions, intervals, prediction sets, and task variants.",
    "calibration_decisions": "Probability calibration, abstention, and decision rules.",
    "explain": "Attribution, partial dependence, and influence over context rows.",
    "context": "Selecting, weighting, and updating the labeled inference context.",
    "data": "Input schemas, streaming readers, and column-level feature builders.",
    "adapt": "Self-training, fine-tuning, distillation, and shift correction.",
    "evaluate": "Metrics, slices, comparisons, backtests, and selection strategies.",
    "ensemble": "Combining and inspecting fitted predictors.",
}


def groups() -> tuple[str, ...]:
    """Return the group names in declaration order."""
    return tuple(GROUPS)


def modules(group: str) -> tuple[str, ...]:
    """Return the public module names in ``group``.

    Raises :class:`KeyError` when ``group`` is unknown.
    """
    return GROUPS[group]


def group_of(module: str) -> str | None:
    """Return the group that lists ``module``, or ``None`` when unlisted."""
    for name, members in GROUPS.items():
        if module in members:
            return name
    return None

"""Multi-target regression with marginal Lattice prediction distributions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from sys import modules
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import r2_score
from sklearn.utils import _safe_indexing
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from .._sklearn.sklearn_utils import _get_feature_names, _num_features, _num_samples, validate_data

__all__ = ["MultiTargetRegressor"]

_MATRIX_OUTPUTS = ("quantiles", "raw_quantiles")
_OUTPUTS = ("mean", "median", "variance", *_MATRIX_OUTPUTS)


def _targets(y: Any) -> tuple[np.ndarray, tuple[Any, ...] | None]:
    columns = getattr(y, "columns", None)
    names = tuple(columns) if columns is not None else None
    if np.iscomplexobj(y):
        raise ValueError("Targets must be real-valued")
    pandas = modules.get("pandas")
    try:
        if pandas is not None and isinstance(y, (pandas.DataFrame, pandas.Series)):
            values = y.to_numpy(dtype=float, na_value=np.nan)
        else:
            values = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Targets must be numeric") from exc
    if values.ndim == 1:
        values = values[:, None]
        name = getattr(y, "name", None)
        if name is not None:
            names = (name,)
    if values.ndim != 2 or not all(values.shape):
        raise ValueError("y must contain a nonempty vector or matrix of continuous targets")
    if np.isinf(values).any():
        raise ValueError("Targets cannot contain infinite values")
    if names is not None and (len(set(names)) != len(names) or any(name is None or name != name for name in names)):
        raise ValueError("Target column names must be unique and non-missing")
    return values, names


def _sample_weights(weights: Any, n_rows: int) -> np.ndarray | None:
    if weights is None:
        return None
    if np.iscomplexobj(weights):
        raise ValueError("sample_weight must be real-valued")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n_rows,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weight must contain one finite nonnegative weight per row")
    return weights


class MultiTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit one regressor per target and retain the fitted target column order.

    ``estimator`` is a cloneable single-target regressor such as
    ``LatticeRegressor``. Each clone fits its own regression context. The
    wrapper can also return marginal quantiles when the underlying estimator
    supports Lattice's ``output_type`` and ``alphas`` arguments.

    ``missing='drop'`` omits incomplete rows separately for each target.
    The default ``missing='raise'`` requires every target value to be present.
    The fitted ``target_names_`` attribute stores target column names or
    numeric column indices. ``n_observed_`` counts the observations per target.
    """

    def __init__(self, estimator: Any, *, missing: str = "raise"):
        self.estimator = estimator
        self.missing = missing

    def _check_observed(self, target: np.ndarray, names: tuple[Any, ...], *, min_rows: int) -> np.ndarray:
        observed = ~np.isnan(target)
        if self.missing not in ("drop", "raise"):
            raise ValueError("missing must be 'drop' or 'raise'")
        if self.missing == "raise" and not np.all(observed):
            raise ValueError("Targets contain missing values. Use missing='drop' to omit rows per target.")
        incomplete = np.flatnonzero(observed.sum(axis=0) < min_rows)
        if len(incomplete):
            raise ValueError(f"Target {names[incomplete[0]]!r} requires at least {min_rows} observed row(s)")
        return observed

    def fit(self, X: Any, y: Any, *, sample_weight: Any = None, **fit_params: Any) -> MultiTargetRegressor:
        """Fit on observed targets and subset sample weights to the same rows.

        Supply ``sample_weight`` when the underlying estimator accepts it.
        Other fit parameters are forwarded unchanged to every estimator.
        """
        target, columns = _targets(y)
        check_consistent_length(X, target)
        if getattr(X, "ndim", 2) != 2 or (n_features := _num_features(X)) == 0:
            raise ValueError("X must be a 2D array with at least one feature")
        feature_names = _get_feature_names(X)
        names = columns if columns is not None else tuple(range(target.shape[1]))
        observed = self._check_observed(target, names, min_rows=1)
        weights = _sample_weights(sample_weight, len(target))
        if weights is not None and not (observed & (weights[:, None] > 0)).any(axis=0).all():
            raise ValueError("Each target must have at least one observed row with positive sample weight")

        estimators = []
        for i, mask in enumerate(observed.T):
            context = X if mask.all() else _safe_indexing(X, np.flatnonzero(mask))
            kwargs = fit_params if weights is None else dict(fit_params, sample_weight=weights[mask])
            estimators.append(clone(self.estimator).fit(context, target[mask, i], **kwargs))

        self.estimators_ = tuple(estimators)
        self.target_names_ = names
        self.n_observed_ = observed.sum(axis=0)
        self.n_features_in_ = n_features
        self._named_targets_ = columns is not None
        if feature_names is not None:
            self.feature_names_in_ = feature_names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def predict(
        self,
        X: Any,
        output_type: str | Sequence[str] = "mean",
        alphas: Sequence[float] | None = None,
        **predict_params: Any,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Stack predictions on the target axis.

        ``mean``, ``median`` and ``variance`` have shape ``(rows, targets)``.
        ``quantiles`` and ``raw_quantiles`` have shape ``(rows, targets,
        quantiles)``. Multiple output types return a dictionary keyed by type.
        Custom quantile levels follow the order of ``alphas``. Additional
        arguments are forwarded to each fitted estimator's ``predict``.
        """
        check_is_fitted(self, "estimators_")
        outputs = (output_type,) if isinstance(output_type, str) else tuple(output_type)
        if (
            not outputs
            or any(not isinstance(kind, str) or kind not in _OUTPUTS for kind in outputs)
            or len(set(outputs)) != len(outputs)
        ):
            raise ValueError(f"output_type must contain distinct values selected from {_OUTPUTS}")
        levels = None
        if alphas is not None:
            if np.iscomplexobj(alphas):
                raise ValueError("alphas must contain real-valued probabilities")
            levels = np.asarray(alphas, dtype=float)
            if "quantiles" not in outputs or levels.ndim != 1 or not len(levels):
                raise ValueError("alphas must be a nonempty vector and requires output_type='quantiles'")
            if not np.all((levels >= 0) & (levels <= 1)):
                raise ValueError("alphas must contain only probabilities in [0, 1]")
            predict_params["alphas"] = levels.tolist()
        if outputs != ("mean",):
            predict_params["output_type"] = outputs[0] if len(outputs) == 1 else list(outputs)

        if getattr(X, "ndim", 2) != 2:
            raise ValueError("X must be a 2D array with at least one feature")
        validate_data(self, X, reset=False, skip_check_array=True)
        n_rows = _num_samples(X)
        per_output = {kind: [] for kind in outputs}
        for name, estimator in zip(self.target_names_, self.estimators_):
            raw = estimator.predict(X, **predict_params)
            if not isinstance(raw, Mapping) and len(outputs) == 1:
                raw = {outputs[0]: raw}
            if not isinstance(raw, Mapping) or set(raw) != set(outputs):
                raise ValueError(f"Estimator for target {name!r} did not return all requested output types")
            for kind, values in per_output.items():
                array = np.asarray(raw[kind])
                expected_ndim = 2 if kind in _MATRIX_OUTPUTS else 1
                if array.ndim != expected_ndim or len(array) != n_rows or (values and array.shape != values[0].shape):
                    raise ValueError(f"Inconsistent {kind} prediction shape for target {name!r}: {array.shape}")
                if kind == "quantiles" and levels is not None and array.shape[1] != len(levels):
                    raise ValueError(f"Estimator for target {name!r} returned the wrong number of quantiles")
                values.append(array)
        result = {kind: np.stack(values, axis=1) for kind, values in per_output.items()}
        return result[outputs[0]] if isinstance(output_type, str) else result

    def score(self, X: Any, y: Any, sample_weight: Any = None) -> float:
        """Average per-target R², using the available rows for each target."""
        check_is_fitted(self, "estimators_")
        target, columns = _targets(y)
        check_consistent_length(X, target)
        if target.shape[1] != len(self.target_names_):
            raise ValueError(f"Expected {len(self.target_names_)} target columns, got {target.shape[1]}")
        if columns is not None and self._named_targets_:
            positions = {name: i for i, name in enumerate(columns)}
            if positions.keys() != set(self.target_names_):
                raise ValueError("The target column names must match the names used during fit")
            target = target[:, [positions[name] for name in self.target_names_]]
        observed = self._check_observed(target, self.target_names_, min_rows=2)
        weights = _sample_weights(sample_weight, len(target))
        if weights is not None and not (observed & (weights[:, None] > 0)).any(axis=0).all():
            raise ValueError("Each target must have at least one observed row with positive sample weight")

        predictions = self.predict(X)
        return float(np.mean([
            r2_score(target[mask, i], predictions[mask, i], sample_weight=None if weights is None else weights[mask])
            for i, mask in enumerate(observed.T)
        ]))

    def _more_tags(self):
        return {"multioutput": True}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags

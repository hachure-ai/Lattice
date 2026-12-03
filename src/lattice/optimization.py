"""Candidate acquisition from a fitted Lattice regressor."""

from numbers import Integral
from typing import Literal

import numpy as np


def expected_improvement(
    regressor,
    X,
    *,
    best_value: float,
    direction: Literal["minimize", "maximize"] = "minimize",
    n_quantiles: int = 64,
) -> np.ndarray:
    """Score each candidate by its approximate expected improvement.

    Fit the regressor on previously evaluated candidates. Pass the best
    observed objective value, in the same units as the regression target.
    The function integrates positive improvement over evenly spaced quantile
    midpoints and returns one nonnegative score per candidate in input order.
    Higher scores are preferred for either direction. The estimator is reused
    as fitted, including its prediction cache when enabled.
    """
    if direction not in ("minimize", "maximize"):
        raise ValueError("direction must be 'minimize' or 'maximize'.")
    if isinstance(n_quantiles, bool) or not isinstance(n_quantiles, Integral) or n_quantiles < 1:
        raise ValueError("n_quantiles must be a positive integer.")
    best_value = float(best_value)
    if not np.isfinite(best_value):
        raise ValueError("best_value must be finite.")

    levels = (np.arange(n_quantiles) + 0.5) / n_quantiles
    quantiles = np.asarray(
        regressor.predict(X, output_type="quantiles", alphas=levels.tolist()),
        dtype=np.float64,
    )
    if quantiles.ndim != 2 or quantiles.shape[1] != n_quantiles:
        raise ValueError("The regressor must return one row of quantiles per candidate.")
    if not np.isfinite(quantiles).all():
        raise ValueError("The regressor returned nonfinite quantiles.")

    improvement = best_value - quantiles if direction == "minimize" else quantiles - best_value
    return np.maximum(improvement, 0).mean(axis=1)

"""Autoregressive sampling for numeric tables."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeRegressor


class ConditionalTabularSampler(BaseEstimator):
    """Generate numeric rows from a chain of fitted conditional regressors.

    The first feature is sampled from its observed marginal. Each later
    feature is generated from predicted quantiles conditioned on the features
    before it in ``feature_order``. The default order is the input order.
    A column that is constant in the training data stays constant.
    """

    def __init__(self, regressor=None, *, feature_order=None, n_quantiles: int = 64):
        self.regressor = regressor
        self.feature_order = feature_order
        self.n_quantiles = n_quantiles

    def fit(self, X, y=None):
        """Fit the conditional regressors on observed targets in X."""
        table = np.asarray(X, dtype=np.float64)
        if table.ndim != 2 or min(table.shape) == 0 or np.isinf(table).any():
            raise ValueError("X must be a nonempty numeric table without infinite values.")
        if (
            isinstance(self.n_quantiles, bool) or not isinstance(self.n_quantiles, Integral)
            or self.n_quantiles < 2
        ):
            raise ValueError("n_quantiles must be an integer at least 2.")
        order = tuple(range(table.shape[1])) if self.feature_order is None else tuple(self.feature_order)
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in order) or (
            sorted(order) != list(range(table.shape[1]))
        ):
            raise ValueError("feature_order must be a permutation of all column indices.")

        models, marginals = {}, {}
        for step, column in enumerate(order):
            observed = ~np.isnan(table[:, column])
            targets = table[observed, column]
            if targets.size == 0:
                raise ValueError(f"Feature {column} has no observed training values.")
            if step == 0 or np.all(targets == targets[0]):
                marginals[column] = targets
            else:
                model = LatticeRegressor() if self.regressor is None else clone(self.regressor)
                model.fit(table[np.ix_(observed, order[:step])], targets)
                models[column] = model

        self.models_ = models
        self.marginals_ = marginals
        self.feature_order_ = order
        self.n_features_in_ = table.shape[1]
        self.quantile_levels_ = (np.arange(self.n_quantiles) + 0.5) / self.n_quantiles
        return self

    def generate(self, n_samples: int, *, prefix=None, random_state=None) -> np.ndarray:
        """Generate one row per sample, optionally fixing a known feature prefix.

        Prefix columns follow ``feature_order_``. The returned columns always
        follow the training input order. Sampling interpolates between equally
        spaced quantile levels and clips probability tails to their endpoints.
        """
        check_is_fitted(self, "feature_order_")
        if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer.")
        order = self.feature_order_
        generated = np.empty((n_samples, self.n_features_in_))
        start = 0
        if prefix is not None:
            values = np.asarray(prefix, dtype=np.float64)
            if (
                values.ndim != 2 or values.shape[0] != n_samples
                or values.shape[1] > self.n_features_in_ or not np.isfinite(values).all()
            ):
                raise ValueError("prefix must supply finite values for the first features of each row.")
            start = values.shape[1]
            generated[:, order[:start]] = values

        rng = np.random.default_rng(random_state)
        n_quantiles = len(self.quantile_levels_)
        rows = np.arange(n_samples)
        for step in range(start, len(order)):
            column = order[step]
            if column in self.marginals_:
                generated[:, column] = rng.choice(self.marginals_[column], size=n_samples)
                continue
            quantiles = np.asarray(self.models_[column].predict(
                generated[:, order[:step]], output_type="quantiles", alphas=self.quantile_levels_.tolist()
            ))
            if (
                quantiles.shape != (n_samples, n_quantiles) or not np.isfinite(quantiles).all()
                or np.any(np.diff(quantiles, axis=1) < 0)
            ):
                raise ValueError("The regressor must return finite, ordered quantiles for each row.")
            positions = np.clip(rng.random(n_samples) * n_quantiles - 0.5, 0, n_quantiles - 1)
            lower = positions.astype(int)
            upper = np.minimum(lower + 1, n_quantiles - 1)
            fraction = positions - lower
            generated[:, column] = (1 - fraction) * quantiles[rows, lower] + fraction * quantiles[rows, upper]
        return generated

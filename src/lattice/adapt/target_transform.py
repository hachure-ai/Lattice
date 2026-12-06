"""Monotone target transformations for Lattice regression quantiles."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from .._sklearn import LatticeRegressor


_TRANSFORMS = {"log1p": (np.log1p, np.expm1), "asinh": (np.arcsinh, np.sinh)}


class TargetTransformedRegressor(RegressorMixin, BaseEstimator):
    """Fit a regressor in transformed target space and invert its quantiles.

    ``log1p`` accepts targets strictly above -1; ``asinh`` accepts any finite
    real target. Both maps preserve quantile order. ``predict`` returns the
    original-scale median by default. Its mean option approximates the
    expectation by averaging equally spaced inverse-transformed quantiles.
    """

    def __init__(self, regressor=None, *, transform: str = "log1p", n_mean_quantiles: int = 64):
        self.regressor = regressor
        self.transform = transform
        self.n_mean_quantiles = n_mean_quantiles

    def fit(self, X, y):
        """Clone and fit the regressor on transformed targets."""
        if self.transform not in _TRANSFORMS:
            raise ValueError("transform must be 'log1p' or 'asinh'.")
        if (
            isinstance(self.n_mean_quantiles, bool) or not isinstance(self.n_mean_quantiles, Integral)
            or self.n_mean_quantiles < 1
        ):
            raise ValueError("n_mean_quantiles must be a positive integer.")
        targets = np.asarray(y, dtype=np.float64)
        if targets.ndim != 1 or targets.size == 0 or not np.isfinite(targets).all():
            raise ValueError("y must contain one-dimensional finite targets.")
        if self.transform == "log1p" and np.any(targets <= -1):
            raise ValueError("log1p requires targets strictly above -1.")

        forward, _ = _TRANSFORMS[self.transform]
        regressor = LatticeRegressor() if self.regressor is None else clone(self.regressor)
        regressor.fit(X, forward(targets))
        self.regressor_ = regressor
        self.transform_ = self.transform
        self.n_mean_quantiles_ = self.n_mean_quantiles
        for attribute in ("n_features_in_", "feature_names_in_"):
            if hasattr(regressor, attribute):
                setattr(self, attribute, getattr(regressor, attribute))
            else:
                self.__dict__.pop(attribute, None)
        return self

    def predict(self, X, *, output_type: str = "median", alphas=None) -> np.ndarray:
        """Return original-scale medians, quantiles, or approximate means."""
        check_is_fitted(self, "regressor_")
        if output_type not in ("median", "quantiles", "mean"):
            raise ValueError("output_type must be 'median', 'quantiles', or 'mean'.")
        if output_type == "median":
            transformed = self.regressor_.predict(X, output_type="median")
        else:
            if output_type == "mean":
                levels = (np.arange(self.n_mean_quantiles_) + 0.5) / self.n_mean_quantiles_
            else:
                levels = np.asarray([0.1, 0.5, 0.9] if alphas is None else alphas, dtype=np.float64)
                if levels.ndim != 1 or levels.size == 0 or not ((0 < levels) & (levels < 1)).all():
                    raise ValueError("alphas must be a nonempty vector of levels in (0, 1).")
            transformed = self.regressor_.predict(X, output_type="quantiles", alphas=levels.tolist())

        transformed = np.asarray(transformed, dtype=np.float64)
        if output_type == "median" and transformed.ndim != 1:
            raise ValueError("The regressor must return a vector of medians.")
        if output_type != "median" and (transformed.ndim != 2 or transformed.shape[1] != len(levels)):
            raise ValueError("The regressor must return one column per requested quantile.")
        _, inverse = _TRANSFORMS[self.transform_]
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = inverse(transformed)
        if not np.isfinite(predictions).all():
            raise ValueError("Inverse target transformation produced nonfinite predictions.")
        if output_type == "mean":
            return (predictions / self.n_mean_quantiles_).sum(axis=1)
        return predictions

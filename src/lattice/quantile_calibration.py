"""Recalibrate Lattice regression quantiles on a held-out sample."""

import numpy as np
import torch
from sklearn.exceptions import NotFittedError


class PITCalibratedRegressor:
    """Learn a monotone mapping from quantile levels to base model levels.

    Start with a fitted Lattice regressor and use independent calibration rows.
    For each observed target, evaluate its predicted cumulative probability
    (its probability integral transform, or PIT). The empirical quantiles of
    these values map requested probabilities to the base model's quantile
    levels. This targets marginal calibration across the population represented
    by the calibration sample. Recalibrate whenever the base model changes.
    """

    def __init__(self, regressor):
        self.regressor = regressor

    @torch.inference_mode()
    def calibrate(self, X, y):
        """Fit the probability mapping without refitting the base model."""
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) < 2 or not np.isfinite(y).all():
            raise ValueError("Provide at least two finite calibration targets")
        quantiles = np.asarray(self.regressor.predict(X, output_type="raw_quantiles"), dtype=float)
        if (
            quantiles.ndim != 2 or quantiles.shape[0] != len(y)
            or not np.isfinite(quantiles).all()
        ):
            raise ValueError("Provide matching calibration rows with finite predicted quantiles")
        distribution = self.regressor.model_.quantile_dist(torch.from_numpy(np.ascontiguousarray(quantiles)))
        pit = distribution.cdf(torch.from_numpy(np.ascontiguousarray(y))).cpu().numpy()
        if pit.shape != y.shape or not np.isfinite(pit).all() or np.any((pit < 0) | (pit > 1)):
            raise ValueError("The regressor must return one finite cumulative probability per row")

        positions = (np.arange(len(y)) + 0.5) / len(y)
        self.pit_values_ = pit.copy()
        self.quantile_levels_ = np.r_[0.0, positions, 1.0]
        self.base_levels_ = np.r_[0.0, np.sort(pit), 1.0]
        self._calibrated_regressor = self.regressor
        return self

    def map_levels(self, levels) -> np.ndarray:
        """Return the corresponding base model level for each requested level."""
        if not hasattr(self, "_calibrated_regressor") or self._calibrated_regressor is not self.regressor:
            raise NotFittedError("Calibrate the fitted regressor before mapping quantile levels")
        levels = np.atleast_1d(np.asarray(levels, dtype=float))
        if levels.ndim != 1 or len(levels) == 0 or not np.all((levels > 0) & (levels < 1)):
            raise ValueError("levels must be strictly between zero and one")

        # The base quantile predictor evaluates probabilities in float32.
        lower = np.finfo(np.float32).tiny
        upper = np.nextafter(np.float32(1), np.float32(0))
        return np.clip(np.interp(levels, self.quantile_levels_, self.base_levels_), lower, upper)

    def predict(self, X) -> np.ndarray:
        """Return the base regressor's usual point predictions."""
        return self.regressor.predict(X)

    def predict_quantiles(self, X, levels) -> np.ndarray:
        """Return calibrated quantiles in the requested level order."""
        mapped = self.map_levels(levels)
        return self.regressor.predict(X, output_type="quantiles", alphas=mapped.tolist())

    def predict_interval(self, X, *, coverage: float = 0.9) -> np.ndarray:
        """Return equal-tailed intervals from the recalibrated quantiles."""
        if not 0 < coverage < 1:
            raise ValueError("coverage must be strictly between zero and one")
        tail = (1 - coverage) / 2
        return self.predict_quantiles(X, [tail, 1 - tail])

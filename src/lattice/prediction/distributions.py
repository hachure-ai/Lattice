"""Reusable predictive distributions for fitted Lattice regressors."""

from numbers import Integral

import numpy as np
import torch


class PredictiveDistribution:
    """Distribution snapshot over query rows returned by ``predict_distribution``."""

    def __init__(self, distribution, n_rows: int):
        self._distribution = distribution
        self._n_rows = n_rows

    @torch.inference_mode()
    def quantile(self, levels) -> np.ndarray:
        """Evaluate a common scalar level or a vector of levels for each row."""
        levels = torch.as_tensor(np.asarray(levels), dtype=torch.float32)
        if levels.ndim > 1 or levels.numel() == 0 or not ((0 < levels) & (levels < 1)).all():
            raise ValueError("levels must be strictly between 0 and 1.")
        return self._distribution.icdf(levels).numpy()

    @torch.inference_mode()
    def cdf(self, thresholds) -> np.ndarray:
        """Return P(Y <= threshold) at one common threshold or one threshold per row."""
        values = torch.as_tensor(np.asarray(thresholds), dtype=torch.float32)
        if values.ndim == 0:
            values = values.expand(self._n_rows)
        if values.shape != (self._n_rows,) or not torch.isfinite(values).all():
            raise ValueError("thresholds must be one finite value or one finite value per row.")
        return self._distribution.cdf(values).numpy()

    def exceedance_probability(self, thresholds) -> np.ndarray:
        """Return P(Y > threshold) for each row."""
        return 1.0 - self.cdf(thresholds)

    @torch.inference_mode()
    def sample(self, n_samples: int, *, random_state=None) -> np.ndarray:
        """Draw independent marginal samples, one output row per query row."""
        if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer.")
        rng = np.random.default_rng(random_state)
        levels = rng.random((self._n_rows, n_samples), dtype=np.float32)
        eps = np.finfo(np.float32).eps
        levels = np.clip(levels, eps, 1 - eps)
        return self._distribution.icdf(torch.from_numpy(levels)).numpy()


@torch.inference_mode()
def predict_distribution(regressor, X) -> PredictiveDistribution:
    """Run prediction once and expose CDF, quantile, and marginal sampling methods.

    The snapshot uses the regressor checkpoint's quantile grid and its tail
    interpolation, with the ensemble's raw quantiles on the target scale.
    """
    quantiles = np.array(regressor.predict(X, output_type="raw_quantiles"), dtype=np.float32, copy=True)
    distribution = regressor.model_.quantile_dist(torch.from_numpy(quantiles))
    return PredictiveDistribution(distribution, len(quantiles))

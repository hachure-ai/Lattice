"""Lattice 1.1 single-target estimators with Hub or local checkpoints.

The top-level estimators select this implementation for 1.1 checkpoints.
Tiny defaults to the first four members of the eight-member recipe.
"""

from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    check_consistent_length,
    check_is_fitted,
    column_or_1d,
)

from ._model.class_partition import group_bounds
from ._sklearn.base import _download_checkpoint, _torch_load_checkpoint
from ._sklearn.checkpoint import checkpoint_version, v11_size
from ._sklearn.regression_inference import aggregate_quantiles
from ._sklearn.sklearn_utils import validate_data
from ._v11 import batching
from ._v11.many_class import NATIVE_CLASSES
from ._v11.model import Network
from ._v11.preprocessing import MEMBERS, Ensemble

__all__ = ["LatticeClassifier", "LatticeRegressor"]


@torch.inference_mode()
def _network(weights, *, classification, size, device):
    model = Network(classification=classification, size=size, device=device)
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError("Checkpoint does not match the Lattice 1.1 size or task.") from exc
    return model.eval()


class _Estimator(BaseEstimator):
    n_estimators = MEMBERS
    kv_cache_device = "auto"

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        model_size: str = "small",
        device: str | torch.device | None = None,
        kv_cache: bool = False,
        kv_cache_device: str = "auto",
        categorical_indices: list[int] | None = None,
        random_state: int = 0,
        n_estimators: int | None = None,
    ):
        self.model_path = model_path
        self.model_size = model_size
        self.device = device
        self.kv_cache = kv_cache
        self.kv_cache_device = kv_cache_device
        self.categorical_indices = categorical_indices
        self.random_state = random_state
        self.n_estimators = n_estimators

    def __setstate__(self, state):
        if "is_fitted_" in state and "n_estimators_" not in state:
            state["n_estimators_"] = state.get("n_estimators", MEMBERS)
        super().__setstate__(state)

    def _load_model(self):
        if self.model_path is None:
            filename = "cls.ckpt" if self._classification else "reg.ckpt"
            size = "default" if self.model_size == "small" else self.model_size
            path = _download_checkpoint(filename, size, "1.1")
        else:
            path = Path(self.model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"Expected a local Lattice 1.1 state dict at {path}"
            )
        checkpoint = _torch_load_checkpoint(path)
        if checkpoint_version(checkpoint) != "1.1":
            raise ValueError("Expected a Lattice 1.1 checkpoint.")
        if v11_size(checkpoint, classification=self._classification) != self.model_size:
            raise ValueError("Checkpoint does not match the Lattice 1.1 model_size.")
        self.model_ = _network(
            checkpoint.get("state_dict", checkpoint),
            classification=self._classification,
            size=self.model_size,
            device=self.device_,
        )

    def _autocast(self):
        if (
            self.device_.type == "cuda"
            and torch.cuda.get_device_capability(self.device_)[0] >= 8
        ):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def fit(self, X, y):
        """Fit transforms on the training rows and optionally cache their context."""
        return self._fit(X, y)

    @torch.inference_mode()
    def _fit(self, X, y, *, owner=None):
        for key in ("is_fitted_", "n_estimators_", "model_", "ensemble_", "cache_", "support_"):
            self.__dict__.pop(key, None)
        if self.model_size not in ("small", "tiny"):
            raise ValueError("model_size must be 'small' or 'tiny'")
        allowed = (4, MEMBERS) if self.model_size == "tiny" else (MEMBERS,)
        members = allowed[0] if self.n_estimators is None else self.n_estimators
        if not isinstance(members, (int, np.integer)) or members not in allowed:
            raise ValueError("n_estimators must be 8, or 4 for Tiny")
        self.n_estimators_ = members
        if self.kv_cache_device not in ("auto", "cpu"):
            raise ValueError("kv_cache_device must be 'auto' or 'cpu'")
        if not isinstance(self.kv_cache, bool):
            raise TypeError("kv_cache must be a boolean")
        if (
            not isinstance(self.random_state, (int, np.integer))
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer")
        if y is None:
            raise ValueError("A target vector y is required")
        if not hasattr(X, "shape"):
            X = np.asarray(X)
        y = column_or_1d(y)
        if X.ndim != 2 or X.shape[1] == 0 or len(y) < 2:
            raise ValueError("Provide at least two training rows and one feature")
        check_consistent_length(X, y)
        if owner is None:
            X, y = validate_data(self, X, y, dtype=None, skip_check_array=True)
            if self._classification:
                check_classification_targets(y)
        else:
            # The public estimator already validated the columns and target.
            self.n_features_in_ = owner.n_features_in_
            if hasattr(owner, "feature_names_in_"):
                self.feature_names_in_ = owner.feature_names_in_
        if self._classification:
            self.classes_, labels = np.unique(y, return_inverse=True)
            if len(self.classes_) < 2:
                raise ValueError("Classification requires at least 2 classes")
            if len(self.classes_) > NATIVE_CLASSES and self.kv_cache:
                raise ValueError("For more than 10 classes, set kv_cache=False")
        else:
            if not np.isfinite(np.asarray(y, dtype=np.float64)).all():
                raise ValueError("Regression targets must be finite")
            self.scaler_ = StandardScaler()
            labels = self.scaler_.fit_transform(y.reshape(-1, 1)).ravel()
        self.device_ = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if self.device_.type not in {"cuda", "cpu"}:
            raise ValueError("Use a CPU or CUDA device")
        if owner is None:
            self._load_model()
        else:
            self.model_ = owner.model_
        cat = self.categorical_indices
        if cat is None and hasattr(X, "dtypes") and hasattr(X, "iloc"):
            cat = [i for i, dtype in enumerate(X.dtypes) if dtype.kind not in "iuf"]
        if cat is None and getattr(getattr(X, "dtype", None), "kind", None) in {
            "O",
            "U",
            "S",
        }:
            cat = [
                i
                for i, column in enumerate(X.T)
                if any(isinstance(value, (str, bytes)) for value in column)
            ]
        # Preserve the published seed-zero recipe and deeper recursive partitions.
        k = len(self.classes_) if self._classification else 0
        diversify = self.random_state != 0 and 2 < k <= NATIVE_CLASSES**2
        self.ensemble_ = Ensemble(
            self._classification,
            cat if cat is not None else [],
            int(self.random_state),
            self.device_,
            diversify=diversify,
        )
        x, targets = self.ensemble_.fit_transform(X, labels, n_estimators=self.n_estimators_)
        self.cache_ = None
        if self.kv_cache:
            self.cache_ = batching.build(self, x, targets)
        else:
            self.support_ = x, targets
            if diversify and k > NATIVE_CLASSES:
                # Use the same within-group indices as the ICL leaves.
                bounds = group_bounds(k, NATIVE_CLASSES)
                local = [i for lo, hi in zip(bounds, bounds[1:]) for i in range(hi - lo)]
                self.support_ += (targets.new_tensor(local)[targets],)
        self.is_fitted_ = True
        return self

    @torch.inference_mode()
    def set_inference_device(self, device):
        """Move the network. A host cache stays on the CPU between predictions."""
        check_is_fitted(self, "is_fitted_")
        device = torch.device(device)
        if device.type not in {"cpu", "cuda"}:
            raise ValueError("Use a CPU or CUDA device")
        self.model_.to(device)
        self.ensemble_.to(device)
        if device.type == "cpu":
            if self.cache_ is not None:
                self.cache_ = self.cache_.cpu()
            else:
                self.support_ = tuple(t.cpu() for t in self.support_)
        self.device_ = device
        return self

    @torch.inference_mode()
    def _cpu_context(self):
        """Snapshot the fitted context without moving the live model or its views."""
        engine = copy(self)
        del engine.model_
        engine.device_ = torch.device("cpu")
        if self.device_.type != "cpu":
            engine.ensemble_ = copy(self.ensemble_)
            engine.ensemble_.views = [copy(view) for view in self.ensemble_.views]
            engine.ensemble_.to(engine.device_)
            if self.cache_ is None:
                engine.support_ = tuple(t.cpu() for t in self.support_)
            else:
                engine.cache_ = self.cache_.cpu()
        return engine

    def _stage_context(self):
        # Stage the context inside predict, once for all query chunks. With
        # explicit CPU residency, only this request owns the staged copy.
        device = next(self.model_.parameters()).device
        if self.cache_ is None:
            if self.support_[0].device != device:
                self.support_ = tuple(t.to(device) for t in self.support_)
            return
        if self.cache_.device != device:
            self.cache_ = self.cache_.to(device)
        # Keep BF16 while offloaded. Convert only if actually serving on CPU.
        reduced = (torch.float16, torch.bfloat16)
        if device.type == "cpu" and any(
            t.dtype in reduced for t in self.cache_._tensors()
        ):
            self.cache_ = self.cache_._apply_tensor(
                lambda t: t.float() if t.dtype in reduced else t
            )

    def _chunk(self, encoded, *, return_logits=False, cache=None):
        g = self.ensemble_
        x = g.transform(encoded)
        with self._autocast():
            if self.cache_ is not None:
                dtype = torch.long if self._classification else torch.float32
                y = x.new_empty((self.n_estimators_, 0), dtype=dtype)
                out = self.model_(x, y, g.mask, cache=self.cache_ if cache is None else cache)
            else:
                context, y = self.support_[:2]
                row_labels = self.support_[2] if len(self.support_) > 2 else None
                batch = batching.build_batch(
                    self, context.size(1) + len(encoded), x.size(-1)
                )
                parts = []
                for i in range(0, self.n_estimators_, batch):
                    sl = slice(i, i + batch)
                    inputs = torch.cat([context[sl], x[sl]], dim=1)
                    k = len(self.classes_) if self._classification else 0
                    parts.append(self.model_(
                        inputs, y[sl], g.mask[sl],
                        many_classes=k if k > NATIVE_CLASSES else None,
                        row_labels=row_labels[sl] if row_labels is not None else None,
                    ))
                out = torch.cat(parts)
        if self._classification:
            aligned = out.float().gather(
                2, g.labels[:, None, :].expand(-1, len(encoded), -1)
            )
            logits = aligned.mean(0)
            return logits if return_logits else logits.softmax(-1)
        return aggregate_quantiles(out, g.labels, self.scaler_.scale_[0], self.scaler_.mean_[0])

    @torch.inference_mode()
    def _predict(self, X, *, return_logits=False, keys=None, alphas=None):
        check_is_fitted(self, "is_fitted_")
        if not hasattr(X, "shape"):
            X = np.asarray(X)
        X = validate_data(self, X, reset=False, skip_check_array=True)
        if X.ndim != 2 or not len(X):
            raise ValueError("Expected a nonempty two-dimensional table")
        cache = chunk = None
        if self.cache_ is not None and self.kv_cache_device == "cpu" and self.device_.type == "cuda":
            cache, chunk = batching.stage_host_cache(self, len(X))
        else:
            self._stage_context()
        encoded = self.ensemble_.encoder.transform(X)
        return batching.predict(
            self, encoded, return_logits=return_logits, cache=cache, chunk=chunk, keys=keys, alphas=alphas
        )


class LatticeClassifier(ClassifierMixin, _Estimator):
    """Lattice 1.1 classifier. For more than ten classes, use kv_cache=False."""

    _classification = True

    def predict_proba(self, X):
        """Return probabilities ordered by classes_."""
        return self._predict(X)

    def predict(self, X):
        """Return labels in the input target's vocabulary."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class LatticeRegressor(RegressorMixin, _Estimator):
    """Lattice 1.1 distributional regressor with optional local weights."""

    _classification = False

    def predict(self, X, output_type="mean", alphas=None):
        """Return the same target-scale statistics as the public LatticeRegressor."""
        keys = [output_type] if isinstance(output_type, str) else list(output_type)
        if not keys or not set(keys) <= {"mean", "median", "variance", "raw_quantiles", "quantiles"}:
            raise ValueError("Invalid regression output_type")
        return self._predict(X, keys=keys, alphas=alphas)

"""Class-conditional numerical generation from a frozen Lattice classifier."""

# Inspired by TabKit (Apache-2.0). Independent implementation for Lattice.
# https://github.com/LAMDA-Tabular/TabKit/blob/539ae0f6293b371619edb1d59ab517b8dc4a0672/src/tabkit/tabebm/sampler.py

# Algorithm provenance: Prior Labs GmbH, copyright 2025, Apache-2.0.
# https://github.com/PriorLabs/tabpfn-extensions/tree/a42dd3e2b26c82c39f9bfed88bc3d5cb2c0e171a/src/tabpfn_extensions/tabebm
# Reworked for the native Lattice training forward pass and frozen parameters.

from numbers import Integral, Real

import numpy as np
import torch
from sklearn.base import clone
from sklearn.utils.multiclass import unique_labels

from .._sklearn import LatticeClassifier


def _network(estimator):
    working = clone(estimator)
    if working is estimator:
        raise ValueError("Provide a cloneable Lattice classifier.")
    working.set_params(kv_cache=False)
    working._resolve_device()
    working._load_model()
    if working.model_version_ == "1.1":
        raise NotImplementedError("TabEBM requires a Lattice 1.0 checkpoint.")
    network = working.model_
    if network.max_classes < 2:
        raise ValueError("A classification checkpoint is required.")
    # Use the differentiable training path on a private copy of mapped weights.
    state = {key: value.detach().clone() for key, value in network.state_dict().items()}
    network.load_state_dict(state, assign=True)
    return network.float().train().requires_grad_(False), working.device_


def _draw(network, device, real, count, steps, step_size, noise, rng):
    width = real.shape[1]
    corner = rng.choice([-5., 5.], size=width)
    negatives = [corner, -corner]
    if width > 1:
        other = corner.copy()
        other[rng.permutation(width)[:width // 2]] *= -1
        negatives.extend([other, -other])
    context = torch.as_tensor(np.vstack([real, negatives]), dtype=torch.float32, device=device)
    labels = torch.zeros((1, len(context)), dtype=torch.float32, device=device)
    labels[:, len(real):] = 1
    start = real[rng.integers(len(real), size=count)] + rng.normal(0, noise, (count, width))
    query = torch.as_tensor(start, dtype=torch.float32, device=device)
    for _ in range(steps):
        with torch.enable_grad():
            query = query.detach().requires_grad_()
            table = torch.cat([context, query]).unsqueeze(0)
            logits = network(table, labels)[0, :, :2]
            if logits.shape != (count, 2) or not torch.isfinite(logits).all():
                raise ValueError("Expected finite binary logits per query.")
            energy = -torch.logsumexp(logits, dim=1).sum()
            gradient, = torch.autograd.grad(energy, query)
        jitter = torch.as_tensor(rng.normal(0, noise, query.shape), dtype=query.dtype, device=device)
        query = query.detach() - step_size * gradient + jitter
        if not torch.isfinite(query).all():
            raise ValueError("Nonfinite update. Reduce the step size or noise.")
    return query.cpu().numpy()


class TabEBM:
    """Sample near each class using Langevin updates in standardized coordinates.

    Pass a LatticeClassifier to select the checkpoint and device. The
    sampler uses one frozen network with raw binary logits, bypassing
    sklearn preprocessing, class shuffles and prediction ensembling.
    Use numerical training data only. Generated rows may copy training
    data or violate domain constraints. No privacy guarantee is provided.
    """

    def __init__(self, classifier=None):
        self.classifier = classifier

    def generate(self, X, y, *, n_samples, steps=20, step_size=0.1, noise=0.01, random_state=42):
        """Return n_samples rows per label, preserving constant features."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("TabEBM needs input gradients outside inference mode.")
        for value in (n_samples, steps):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError("n_samples and steps must be positive integers.")
        for value in (step_size, noise):
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= np.finfo(np.float32).max:
                raise ValueError("Invalid step size or noise.")
        if step_size == 0:
            raise ValueError("step_size must be positive.")
        if hasattr(X, "iloc") and hasattr(y, "iloc") and not X.index.equals(y.index):
            raise ValueError("Input indices must match.")
        data = np.asarray(X, dtype=float)
        targets = np.asarray(y)
        if (data.ndim != 2 or not all(data.shape) or not np.isfinite(data).all()
                or targets.shape != (len(data),) or not np.array_equal(targets.astype(object), np.asarray(y, object))):
            raise ValueError("Supply finite numeric rows with one consistent label per row.")
        classes = unique_labels(targets)
        varying = data.min(axis=0) != data.max(axis=0)
        if not varying.any():
            return {label: np.repeat(data[:1], n_samples, axis=0) for label in classes}
        active = data[:, varying]
        center, scale = active.mean(axis=0), active.std(axis=0)
        if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Cannot standardize the training features.")
        z = (active - center) / scale
        rng = np.random.default_rng(random_state)
        estimator = LatticeClassifier(model_version="1.0") if self.classifier is None else self.classifier
        samples = {}
        seed = int(rng.integers(2**31))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            network, device = _network(estimator)
        devices = [device] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            for label in classes:
                draws = _draw(network, device, z[targets == label], n_samples, steps, step_size, noise, rng)
                rows = np.repeat(data[:1], n_samples, axis=0)
                rows[:, varying] = draws * scale + center
                if not np.isfinite(rows).all():
                    raise ValueError("Generated rows exceed floating-point range.")
                samples[label] = rows
        return samples

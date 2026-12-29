"""Episodic fine-tuning for Lattice checkpoints."""

import os
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import torch
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from torch.nn.functional import cross_entropy

from .. import LatticeClassifier, LatticeRegressor


@dataclass(frozen=True)
class FineTuningResult:
    """A fitted classifier, its reusable checkpoint, and training losses."""

    classifier: LatticeClassifier
    checkpoint_path: Path
    losses: tuple[float, ...]


@dataclass(frozen=True)
class RegressionFineTuningResult:
    """A fitted regressor, its reusable checkpoint, and training losses."""

    regressor: LatticeRegressor
    checkpoint_path: Path
    losses: tuple[float, ...]


@torch.enable_grad()
def finetune_classifier(
    classifier: LatticeClassifier,
    X,
    y,
    *,
    output_path: str | Path,
    steps: int = 10,
    support_size: int = 128,
    query_size: int = 32,
    learning_rate: float = 1e-4,
    trainable: Literal["decoder", "all"] = "decoder",
    random_state=42,
) -> FineTuningResult:
    """Adapt a Lattice checkpoint on labeled context–query episodes.

    Each episode fits preprocessing on support rows, reserves at least one
    support label per class, and computes cross-entropy only on query labels.
    The requested support and query sizes are caps. Augmented views and class
    permutations follow the supplied LatticeClassifier configuration.

    ``trainable="decoder"`` adapts the final prediction head.
    ``trainable="all"`` updates all trainable network parameters. The label set
    must fit within the checkpoint's native class capacity. ``random_state``
    controls sampling of the episodes.

    ``output_path`` is a new checkpoint file that any LatticeClassifier can
    load through ``model_path``. The returned classifier uses those weights and
    all labeled rows as its inference context. Existing checkpoints and fitted
    classifiers are left intact. Evaluate on separate rows to measure quality.
    """
    if not isinstance(classifier, LatticeClassifier):
        raise TypeError("classifier must be a LatticeClassifier")
    destination = _training_path(output_path, steps, support_size, query_size, learning_rate, trainable)
    data, labels = _training_table(X, y)
    check_classification_targets(labels)
    encoder = LabelEncoder()
    targets = encoder.fit_transform(labels)
    n_classes = len(encoder.classes_)
    if n_classes < 2 or n_classes == len(labels) or support_size < n_classes:
        raise ValueError("Provide support for at least two classes and at least one extra query row")
    rows_by_class = [np.flatnonzero(targets == label) for label in range(n_classes)]
    fitted, losses = _fit_episodes(
        classifier, data, labels, targets, destination=destination, steps=steps,
        support_size=support_size, query_size=query_size, learning_rate=learning_rate,
        trainable=trainable, random_state=random_state, groups=rows_by_class, objective="cross_entropy",
    )
    return FineTuningResult(fitted, destination, losses)


@torch.enable_grad()
def finetune_regressor(
    regressor: LatticeRegressor,
    X,
    y,
    *,
    output_path: str | Path,
    steps: int = 10,
    support_size: int = 128,
    query_size: int = 32,
    learning_rate: float = 1e-4,
    trainable: Literal["decoder", "all"] = "decoder",
    loss: Literal["pinball", "crps"] = "pinball",
    random_state=42,
) -> RegressionFineTuningResult:
    """Adapt Lattice regression quantiles using labeled context–query episodes.

    Each episode fits preprocessing and target scaling on its support rows.
    The query targets use the same scale and sign convention as each ensemble
    view. Optimize mean pinball loss across the checkpoint's quantiles or
    continuous ranked probability score (CRPS) of its predictive distributions.

    ``trainable="decoder"`` adapts the final prediction head. Use
    ``trainable="all"`` to update the whole network. ``output_path`` is a new
    checkpoint file that a standard LatticeRegressor can load through
    ``model_path``. The returned regressor uses all labeled rows as context.
    Evaluate on separate rows to measure quality.
    """
    if not isinstance(regressor, LatticeRegressor):
        raise TypeError("regressor must be a LatticeRegressor")
    destination = _training_path(output_path, steps, support_size, query_size, learning_rate, trainable)
    if loss not in ("pinball", "crps"):
        raise ValueError("loss must be 'pinball' or 'crps'")
    data, targets = _training_table(X, np.asarray(y, dtype=np.float32))
    if len(targets) < 2 or not np.isfinite(targets).all():
        raise ValueError("Provide at least two labeled rows with finite regression targets")
    fitted, losses = _fit_episodes(
        regressor, data, targets, targets, destination=destination, steps=steps,
        support_size=support_size, query_size=query_size, learning_rate=learning_rate,
        trainable=trainable, random_state=random_state, groups=(), objective=loss,
    )
    return RegressionFineTuningResult(fitted, destination, losses)


def _training_path(output_path, steps, support_size, query_size, learning_rate, trainable):
    destination = Path(output_path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    for value, name in ((steps, "steps"), (support_size, "support_size"), (query_size, "query_size")):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if trainable not in ("decoder", "all"):
        raise ValueError("trainable must be 'decoder' or 'all'")
    return destination


def _training_table(X, y):
    data = X if hasattr(X, "iloc") else np.asarray(X)
    labels = np.asarray(y)
    if data.ndim != 2 or data.shape[1] == 0 or labels.shape != (len(data),):
        raise ValueError("Provide a feature table and one target per row")
    return data, labels


def _fit_episodes(
    estimator, data, labels, targets, *, destination, steps, support_size, query_size,
    learning_rate, trainable, random_state, groups, objective,
):
    n_classes = len(groups)
    n_query = min(query_size, len(targets) - max(n_classes, 1))
    n_support = min(support_size, len(targets) - n_query)
    rng = np.random.default_rng(random_state)
    working = clone(estimator).set_params(kv_cache=False)
    working._resolve_device()
    working._load_model()
    if working.model_version_ == "1.1":
        raise NotImplementedError("Fine-tuning requires a Lattice 1.0 checkpoint.")
    network = working.model_
    if n_classes > network.max_classes:
        raise ValueError("The label set exceeds the checkpoint's native class capacity")
    if n_classes == 0 and network.max_classes != 0:
        raise ValueError("Regression fine-tuning requires a regression checkpoint")
    # The loader can bind weights directly to a shared, memory-mapped checkpoint.
    network.load_state_dict(
        {key: value.clone() for key, value in network.state_dict().items()}, assign=True,
    )
    network.float().train()
    if trainable == "decoder":
        network.requires_grad_(False)
        network.icl_predictor.decoder.requires_grad_(True)
    parameters = [parameter for parameter in network.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)

    old_threads = torch.get_num_threads()
    jobs = working.n_jobs
    if jobs is not None:
        if jobs == 0:
            raise ValueError("n_jobs must be nonzero")
        cores = os.cpu_count() or 1
        threads = min(cores, jobs) if jobs > 0 else max(1, cores + 1 + jobs)
        torch.set_num_threads(threads)

    losses = []
    try:
        for _ in range(steps):
            support, query = _sample_episode(groups, len(labels), n_support, n_query, rng)
            optimizer.zero_grad(set_to_none=True)
            loss = _episode_backward(working, data, targets, support, query, n_classes, objective)
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss)

        checkpoint = {
            "config": working.model_config_,
            "model_impl": working.model_impl_,
            "state_dict": {key: value.detach().cpu() for key, value in network.state_dict().items()},
        }
        _write_checkpoint(checkpoint, destination)
        del checkpoint, optimizer, parameters, network, working
        fitted = clone(estimator).set_params(model_path=destination).fit(data, labels)
    finally:
        if jobs is not None:
            torch.set_num_threads(old_threads)
    return fitted, tuple(losses)


def _sample_episode(rows_by_class, n_rows, n_support, n_query, rng):
    required = np.array([rng.choice(indices) for indices in rows_by_class], dtype=np.intp)
    free = rng.permutation(np.setdiff1d(np.arange(n_rows), required, assume_unique=True))
    extra = free[n_query : n_query + n_support - len(required)]
    return np.sort(np.concatenate((required, extra))), np.sort(free[:n_query])


def _episode_backward(working, data, targets, support, query, n_classes, objective):
    is_frame = hasattr(data, "iloc")
    history = data.iloc[support] if is_frame else data[support]
    held_out = data.iloc[query] if is_frame else data[query]
    y_support, y_query = targets[support], targets[query]
    classification = n_classes > 0
    if not classification:
        scaler = StandardScaler()
        y_support = scaler.fit_transform(y_support[:, None]).ravel()
        y_query = scaler.transform(y_query[:, None]).ravel()
    working._fit_ensemble(history, y_support, classification=classification)
    encoded = working.X_encoder_.transform(held_out)
    generator = working.ensemble_generator_
    n_views = sum(len(views) for views in generator.ensemble_configs_.values())
    signs = getattr(generator, "target_signs_", None)
    total = 0.0
    for key, (features, support_targets) in working._ensemble_data(encoded, mode="both"):
        masks = working._ensemble_cat_masks(key)
        for member in range(len(features)):
            end = member + 1
            X = torch.as_tensor(features[member:end], device=working.device_, dtype=torch.float32)
            y = torch.as_tensor(support_targets[member:end], device=working.device_, dtype=torch.float32)
            logits = working.model_(X, y, **working._cat_kwargs(masks, member, end))
            if classification:
                permutation = generator.class_shuffles_[key][member]
                labels = y_query if permutation is None else np.asarray(permutation)[y_query]
                target = torch.as_tensor(labels, device=working.device_, dtype=torch.long)
                loss = cross_entropy(logits[0, :, :n_classes], target)
            else:
                signed = y_query if signs is None else y_query * signs[member]
                target = torch.as_tensor(signed, device=working.device_, dtype=torch.float32)
                loss = _regression_loss(working.model_.quantile_dist, logits[0], target, objective)
            if not torch.isfinite(loss):
                raise ValueError("Fine-tuning produced a nonfinite loss")
            (loss / n_views).backward()
            total += loss.item() / n_views
    return total


def _regression_loss(quantile_dist, quantiles, target, objective):
    if objective == "crps":
        return quantile_dist(quantiles).crps(target).mean()
    levels = quantile_dist.alpha_levels.to(quantiles)
    residual = target[:, None] - quantiles
    return torch.maximum(levels * residual, (levels - 1) * residual).mean()


def _write_checkpoint(checkpoint, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file and let the filesystem reject a concurrent writer.
    with TemporaryDirectory(prefix=".lattice-checkpoint-", dir=destination.parent) as directory:
        staging = Path(directory) / "checkpoint.ckpt"
        torch.save(checkpoint, staging)
        os.link(staging, destination)

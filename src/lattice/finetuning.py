"""Episodic fine-tuning for Lattice classification checkpoints."""

import os
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import torch
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from torch.nn.functional import cross_entropy

from . import LatticeClassifier


@dataclass(frozen=True)
class FineTuningResult:
    """A fitted classifier, its reusable checkpoint, and training losses."""

    classifier: LatticeClassifier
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

    data = X if hasattr(X, "iloc") else np.asarray(X)
    labels = np.asarray(y)
    if data.ndim != 2 or data.shape[1] == 0 or labels.shape != (len(data),):
        raise ValueError("Provide a feature table and one class label per row")
    check_classification_targets(labels)
    encoder = LabelEncoder()
    targets = encoder.fit_transform(labels)
    n_classes = len(encoder.classes_)
    if n_classes < 2 or n_classes == len(labels) or support_size < n_classes:
        raise ValueError("Provide support for at least two classes and at least one extra query row")
    n_query = min(query_size, len(labels) - n_classes)
    n_support = min(support_size, len(labels) - n_query)
    rows_by_class = [np.flatnonzero(targets == label) for label in range(n_classes)]
    rng = np.random.default_rng(random_state)

    working = clone(classifier).set_params(kv_cache=False)
    working._resolve_device()
    working._load_model()
    network = working.model_
    if n_classes > network.max_classes:
        raise ValueError("The label set exceeds the checkpoint's native class capacity")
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
            support, query = _sample_episode(rows_by_class, len(labels), n_support, n_query, rng)
            optimizer.zero_grad(set_to_none=True)
            loss = _episode_backward(working, data, targets, support, query, n_classes)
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
        fitted = clone(classifier).set_params(model_path=destination).fit(data, labels)
    finally:
        if jobs is not None:
            torch.set_num_threads(old_threads)
    return FineTuningResult(fitted, destination, tuple(losses))


def _sample_episode(rows_by_class, n_rows, n_support, n_query, rng):
    required = np.array([rng.choice(indices) for indices in rows_by_class])
    free = rng.permutation(np.setdiff1d(np.arange(n_rows), required, assume_unique=True))
    extra = free[n_query : n_query + n_support - len(required)]
    return np.sort(np.concatenate((required, extra))), np.sort(free[:n_query])


def _episode_backward(working, data, targets, support, query, n_classes):
    is_frame = hasattr(data, "iloc")
    history = data.iloc[support] if is_frame else data[support]
    held_out = data.iloc[query] if is_frame else data[query]
    working._fit_ensemble(history, targets[support], classification=True)
    encoded = working.X_encoder_.transform(held_out)
    generator = working.ensemble_generator_
    n_views = sum(len(shuffles) for shuffles in generator.class_shuffles_.values())
    total = 0.0
    for key, (features, support_targets) in working._ensemble_data(encoded, mode="both"):
        masks = working._ensemble_cat_masks(key)
        for member, permutation in enumerate(generator.class_shuffles_[key]):
            end = member + 1
            X = torch.as_tensor(features[member:end], device=working.device_, dtype=torch.float32)
            y = torch.as_tensor(support_targets[member:end], device=working.device_, dtype=torch.float32)
            logits = working.model_(X, y, **working._cat_kwargs(masks, member, end))
            labels = targets[query] if permutation is None else np.asarray(permutation)[targets[query]]
            labels = torch.as_tensor(labels, device=working.device_, dtype=torch.long)
            loss = cross_entropy(logits[0, :, :n_classes], labels)
            if not torch.isfinite(loss):
                raise ValueError("Fine-tuning produced a nonfinite classification loss")
            (loss / n_views).backward()
            total += loss.item() / n_views
    return total


def _write_checkpoint(checkpoint, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file and let the filesystem reject a concurrent writer.
    with TemporaryDirectory(prefix=".lattice-checkpoint-", dir=destination.parent) as directory:
        staging = Path(directory) / "checkpoint.ckpt"
        torch.save(checkpoint, staging)
        os.link(staging, destination)

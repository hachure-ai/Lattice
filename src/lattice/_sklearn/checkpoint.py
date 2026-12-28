"""Identify local Lattice checkpoints without relying on file names."""

from collections.abc import Mapping

import torch


def checkpoint_version(checkpoint):
    """Read the release tag, falling back to the original weight layout."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a Lattice checkpoint or state dict.")
    config = checkpoint.get("config", {})
    weights = checkpoint.get("state_dict", checkpoint)
    if not isinstance(config, Mapping) or not isinstance(weights, Mapping):
        raise ValueError("Checkpoint config and state_dict must be mappings.")

    tags = {
        str(source["lattice_version"]).removeprefix("v")
        for source in (checkpoint, config)
        if "lattice_version" in source
    }
    if len(tags) > 1 or not tags.issubset({"1.0", "1.1"}):
        raise ValueError(f"Unsupported or conflicting lattice_version: {sorted(tags)}")
    if "row_embedding.readout_token" in weights and "icl_block.head.2.weight" in weights:
        version = "1.1"
    elif "config" in checkpoint and "state_dict" in checkpoint:
        version = "1.0"
    else:
        raise ValueError("Unrecognized Lattice checkpoint layout.")
    if tags and version not in tags:
        raise ValueError("Checkpoint lattice_version disagrees with its weights.")
    return version


def v11_size(checkpoint, *, classification):
    """Validate task and size against the output projection before allocating a network."""
    head = checkpoint.get("state_dict", checkpoint)["icl_block.head.2.weight"]
    if not isinstance(head, torch.Tensor) or head.ndim != 2:
        raise ValueError("Invalid Lattice 1.1 output projection.")
    size = {512: "tiny", 1024: "small"}.get(head.shape[1])
    task = "classification" if classification else "regression"
    if size is None or head.shape[0] != (10 if classification else 999):
        raise ValueError(f"Checkpoint does not match the Lattice 1.1 size or task ({task}).")
    expected = {"model_size": size, "task": task, "icl_dim": head.shape[1] // 2,
                "max_classes": head.shape[0] if classification else 0}
    if not classification:
        expected["num_quantiles"] = head.shape[0]
    for source in (checkpoint, checkpoint.get("config", {})):
        for key, value in expected.items():
            if source.get(key, value) != value:
                raise ValueError(f"Checkpoint {key} disagrees with its weights (expected {value}).")
    return size

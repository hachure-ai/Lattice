# Inference configuration for Lattice 1.0

`InferenceConfig` is the escape hatch below `batch_size` and `offload_mode`. It gives
per-stage control over the three transformer blocks in the model:

| Stage | What it processes | Typical bottleneck |
| --- | --- | --- |
| `COL_CONFIG` | column-wise embedding | the `(batch, rows, columns, embed_dim)` tensor |
| `ROW_CONFIG` | row interaction | `rows²` attention within a member |
| `ICL_CONFIG` | in-context learning | support rows × query rows |

!!! warning "Advanced surface"
    These settings assume you know the internal architecture. Prefer the estimator's
    `batch_size`, `offload_mode`, `use_amp` and `use_fa3` arguments until they are
    demonstrably insufficient.

## Three ways to pass it

```python
from lattice import InferenceConfig, LatticeClassifier

# 1. Let the estimator build it from its own arguments (default)
clf = LatticeClassifier(model_version="1.0")

# 2. Override a few keys; everything else keeps its default
clf = LatticeClassifier(model_version="1.0", inference_config={
    "COL_CONFIG": {"offload": "cpu", "max_batch_cells": 1_000_000},
})

# 3. Supply a complete configuration; estimator-level device/AMP/offload arguments are ignored
config = InferenceConfig()
config.COL_CONFIG.update({"offload": "disk", "disk_offload_dir": "/scratch/lattice"})
clf = LatticeClassifier(model_version="1.0", inference_config=config)
```

The difference between forms 2 and 3 matters: with a dictionary, the estimator's
`device`, `use_amp`, `use_fa3`, `offload_mode`, `disk_offload_dir` and `verbose` are
applied to the stages you did not mention. With an `InferenceConfig` instance, the
object is used verbatim and those arguments are ignored — including `device`.

## Keys and defaults

Every stage accepts the same key set. Defaults differ where the stage's memory
behaviour differs.

| Key | Default | Meaning |
| --- | --- | --- |
| `device` | `None` | device for the stage; `None` inherits the resolved device |
| `use_amp` | `True` | mixed precision for this stage |
| `use_fa3` | `True` | Flash Attention 3 for this stage |
| `verbose` | `False` | per-stage logging |
| `min_batch_size` | `1` | smallest batch attempted before raising |
| `safety_factor` | `0.8` | shrink factor applied to the memory estimate |
| `max_batch_cells` | `2_000_000` (`0` for ICL) | cap on `batch_items × seq_len` |
| `offload` | `"auto"` (COL), `False` (ROW, ICL) | `"auto"`, `"gpu"`, `"cpu"`, `"disk"`, or a bool |
| `auto_offload_threshold` | `0.5` | fraction of free GPU memory that triggers offload |
| `cpu_safety_factor` | `0.85` | CPU memory safety margin |
| `max_pinned_memory_mb` | `32768.0` | above this, plain pageable memory is used |
| `disk_offload_dir` | `None` | directory for memory-mapped tensors; required for `"disk"` |
| `disk_min_free_mb` | `1024.0` | free space to keep on the target volume |
| `disk_flush_mb` | `8192.0` | flush interval for mapped files |
| `disk_cleanup` | `True` | unlink mapped files when tensors are collected |
| `disk_file_prefix` | `""` | prefix for mapped file names |
| `disk_dtype` | `None` | storage dtype override, e.g. `torch.float16` |
| `disk_safety_factor` | `0.95` | disk space safety margin |
| `use_async` | `True` | asynchronous device-to-host copies |
| `async_depth` | `4` | pending copies before blocking |

The ICL stage batches over tables rather than cells, so splitting it would not shrink
any activation; its `max_batch_cells` default is therefore `0`, which disables the cap.

## Validation

Each stage is a `MgrConfig`, and each key has a declared type and range. Mistakes fail
at construction time with a specific message:

```python
InferenceConfig(COL_CONFIG={"safety_factor": 1.5})
# ValueError: safety_factor must be a float between 0 and 1
```

Unknown keys raise `KeyError` and list the allowed set, which makes typos obvious:

```python
InferenceConfig(COL_CONFIG={"offlaod": "cpu"})
# KeyError: Invalid config key: offlaod. Allowed keys: {...}
```

## Updating after construction

```python
clf = LatticeClassifier(model_version="1.0")
clf.inference_config_          # resolved configuration, available after fit
clf.inference_config_.COL_CONFIG.update({"offload": "cpu"})
```

`inference_config_` is the resolved object used for prediction; `inference_config` is
the constructor argument. Mutating the resolved object is a runtime experiment, not a
configuration: it does not survive pickling, because the configuration is rebuilt from
init parameters on load.

## Recipes

=== "Force everything on the device"

    ```python
    config = {
        "COL_CONFIG": {"offload": "gpu"},
        "ROW_CONFIG": {"offload": "gpu"},
        "ICL_CONFIG": {"offload": "gpu"},
    }
    clf = LatticeClassifier(model_version="1.0", inference_config=config)
    ```

=== "Spill to disk on a shared node"

    ```python
    import torch

    config = {
        "COL_CONFIG": {
            "offload": "disk",
            "disk_offload_dir": "/scratch/lattice",
            "disk_dtype": torch.float16,
            "disk_min_free_mb": 4096,
        }
    }
    clf = LatticeClassifier(model_version="1.0", inference_config=config)
    ```

=== "Cap memory on a small GPU"

    ```python
    config = {
        "COL_CONFIG": {"max_batch_cells": 500_000, "safety_factor": 0.6},
        "ROW_CONFIG": {"max_batch_cells": 500_000},
    }
    clf = LatticeRegressor(model_version="1.0", batch_size="auto", inference_config=config)
    ```

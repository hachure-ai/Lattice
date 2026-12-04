# Checkpoints

Two checkpoints are published, each with a separate file for classification and
regression. The estimators default to the tagged revision `v1.0.1`.

| Model | Parameters | `model_size` | Hub repository | Classification | Regression |
| --- | ---: | --- | --- | --- | --- |
| Lattice | ~38M | `"default"` | [hachure-ai/Lattice](https://huggingface.co/hachure-ai/Lattice) | `cls.ckpt` | `reg.ckpt` |
| Lattice-tiny | ~10M | `"tiny"` | [hachure-ai/Lattice-tiny](https://huggingface.co/hachure-ai/Lattice-tiny) | `cls.ckpt` | `reg.ckpt` |

```python
from lattice import LatticeClassifier, LatticeRegressor

small_clf = LatticeClassifier(model_size="tiny")   # ~40 MB download
full_reg = LatticeRegressor(model_size="default")  # ~150 MB download
```

## Which size should I use?

| | Lattice (~38M) | Lattice-tiny (~10M) |
| --- | --- | --- |
| TabArena Elo | 1,801 | 1,681 |
| TALENT Elo | 2,028.9 | 1,919.0 |
| TabBench-Bio Elo | 1,231 | 1,217 |
| Memory | higher | about a quarter of the weights |
| Best for | final accuracy | CPU inference, tight memory, quick experiments |

Both sizes share the same API and preprocessing. Switching is a single argument, so
`model_size` is a reasonable member of a `GridSearchCV` grid when you can afford the
extra fits. See [Benchmarks](../benchmarks.md) for how the numbers were produced.

## Architecture metadata

Each checkpoint carries its own architecture description, which is read at load time
and exposed as `model_config_`:

```python
clf.fit(X_train, y_train)
print(clf.model_config_)      # configuration dict from the checkpoint
print(clf.model_path_)        # resolved path of the file that was loaded
```

This is why `model_path` works without any additional metadata file: the checkpoint
is self-describing.

## Loading a local checkpoint

```python
clf = LatticeClassifier(model_path="/models/lattice/cls.ckpt")
```

`model_path` takes precedence over `model_size` and suppresses all network access,
which is the supported path for air-gapped evaluation harnesses and for CI.

!!! warning "File names matter"
    `LatticeClassifier` expects a classification checkpoint and `LatticeRegressor` a
    regression checkpoint. Pointing a classifier at `reg.ckpt` fails at load time.

## Cache behaviour

When `model_path` is omitted, `huggingface_hub` downloads the file once and serves it
from the local cache on later runs. Sibling estimators that use the same checkpoint
in the same process also reuse the memory-mapped copy, so fitting many datasets in
one evaluation loop does not re-read the archive each time.

The process-level cache is bounded to two entries (two checkpoints, or two fitted
copies of the same device state). Set `LATTICE_NO_STATE_CACHE=1` to disable it
entirely; see [Environment variables](../reference/environment.md).

## Licensing

The code is Apache-2.0. The published checkpoints are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so non-commercial
use only. If you redistribute a saved estimator that embeds the weights
(`save(save_model_weights=True)`), that file carries the checkpoint licence too.

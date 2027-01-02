# Checkpoints

Both sizes use `cls.ckpt` for classification and `reg.ckpt` for regression.
Both estimators default to 1.1. Both versions support [quantiles and intervals](../guide/regression.md#quantiles-and-prediction-intervals).
ModelScope hosts the 1.1 and 1.0 weights in one repository.

## Select a release

| Checkpoint | Default members | Supported counts |
| --- | ---: | --- |
| 1.1 Small (`model_size="default"`) | 8 | 8 |
| 1.1 Tiny (`model_size="tiny"`) | 4 | 4 or 8 |
| 1.0, either size | 8 | Any positive integer |

With `n_estimators=None`, the estimator chooses the count at fit time, including
for a local 1.1 checkpoint whose size is detected from its weights. Check
`model_version_` and `n_estimators_` after fitting. Tiny uses the first four
members of the same eight-member ensemble. Set `n_estimators=8` to reproduce
the previous 1.1 Tiny recipe.

Set `model_version="1.1"` to use [Small](https://huggingface.co/hachure-ai/Lattice/tree/main/v1.1)
or [Tiny](https://huggingface.co/hachure-ai/Lattice-tiny/tree/main/v1.1).
Each download uses the task entry in the repository's `config.json` and
the checkpoint under `v1.1/` from the same pinned revision.
The same 1.1 files are also available on ModelScope in
[v1.1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-small)
and [v1.1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-tiny);
pass the downloaded file through `model_path`.

```python
from lattice import LatticeClassifier, LatticeRegressor

clf = LatticeClassifier()
tiny = LatticeClassifier(model_size="tiny")
tiny8 = LatticeClassifier(model_size="tiny", n_estimators=8)
original = LatticeClassifier(model_version="1.0")
reg = LatticeRegressor(model_version="1.1", model_size="tiny")
```

With `model_path`, the estimator reads a local file without contacting the
Hub. The default `model_version="auto"` detects the file's version. Setting
an explicit version checks that it matches the file.

## Weight locations

| Model | Parameters | `model_size` | Hugging Face | ModelScope |
| --- | ---: | --- | --- | --- |
| Lattice 1.1 | ~38M | `"default"` | [v1.1](https://huggingface.co/hachure-ai/Lattice/tree/main/v1.1) | [v1.1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-small) |
| Lattice-tiny 1.1 | ~10M | `"tiny"` | [v1.1](https://huggingface.co/hachure-ai/Lattice-tiny/tree/main/v1.1) | [v1.1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-tiny) |
| Lattice 1.0 | ~38M | `"default"` | [hachure-ai/Lattice](https://huggingface.co/hachure-ai/Lattice) | [v1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-small) |
| Lattice-tiny 1.0 | ~10M | `"tiny"` | [hachure-ai/Lattice-tiny](https://huggingface.co/hachure-ai/Lattice-tiny) | [v1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-tiny) |

To use the previous 1.0 weights, set `model_version="1.0"`:

```python
from lattice import LatticeClassifier, LatticeRegressor

small_clf = LatticeClassifier(model_version="1.0", model_size="tiny")   # ~40 MB download
full_reg = LatticeRegressor(model_version="1.0", model_size="default")  # ~150 MB download
```

## Which 1.0 size should I use?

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

## Downloading from ModelScope

Choose the folder above and download the file for your task, or install
`modelscope` with `python -m pip install modelscope` and use its Python client.
The 1.1 weights are in `v1.1-small/` and `v1.1-tiny/`; the 1.0 weights remain in
`v1-small/` and `v1-tiny/`. This example downloads only the smaller 1.1
classification checkpoint.

```python
from modelscope.hub.file_download import model_file_download
from lattice import LatticeClassifier

path = model_file_download(model_id="hachure-ai/Lattice", file_path="v1.1-tiny/cls.ckpt")
clf = LatticeClassifier(model_path=path)
```

For joint prediction, use [Lattice-MT](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-mt)
with `LatticeMT`. See the [ModelScope model card](https://modelscope.cn/models/hachure-ai/Lattice) for an example.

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

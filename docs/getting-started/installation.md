# Installation

Lattice is a pure-Python package. Installing it does not download model weights;
checkpoints are fetched on first use, or supplied explicitly through `model_path`.

For the 1.1 classifier, regressor and size-dependent defaults, install from source with
`pip install git+https://github.com/hachure-ai/Lattice.git`. The 1.0.1 wheel
uses the original defaults.

## Requirements

| Requirement | Minimum | Notes |
| --- | --- | --- |
| Python | 3.10 | 3.10 – 3.14 are declared as supported classifiers |
| PyTorch | 2.9.0 | CPU or CUDA builds both work |
| NumPy, SciPy, scikit-learn | scikit-learn 1.3.0 | pulled in automatically |
| `einops` | 0.7 | rotary embeddings |
| `psutil`, `tqdm`, `huggingface-hub` | – | memory accounting, progress, checkpoint download |

GPU inference additionally benefits from a CUDA build of PyTorch. Flash Attention 3
is optional and only applies to Hopper-class GPUs; see
[Inference performance](../guide/performance.md).

## Install from PyPI

The distribution is published as `hachure-lattice`; the import name stays `lattice`:

```bash
pip install hachure-lattice
```

!!! note "Why not `lattice`"
    The PyPI name `lattice` belongs to an unrelated data-modelling project, so the
    distribution is called `hachure-lattice`. Running `pip install lattice` installs
    that other package. The reasoning is in
    [Packaging and PyPI](../project/packaging.md).

## Install from a GitHub release

Every version tag publishes the wheel and sdist to PyPI and attaches the same files to
the matching GitHub Release:

```bash
pip install https://github.com/hachure-ai/Lattice/releases/download/v1.0.1/hachure_lattice-1.0.1-py3-none-any.whl
```

## Install from source

```bash
git clone https://github.com/hachure-ai/Lattice.git
cd Lattice
pip install -e .
```

Editable installs are the intended workflow for development and for reading the
source while you work through these docs.

=== "CPU only"

    Nothing extra is needed:

    ```bash
    pip install -e .
    ```

=== "CUDA (Linux)"

    Install the CUDA build of PyTorch first, then the `fast` extra. The extra only
    adds Triton on Linux:

    ```bash
    pip install torch --index-url https://download.pytorch.org/whl/cu130
    pip install -e ".[fast]"
    ```

=== "Tests"

    ```bash
    pip install -e ".[test]"
    pytest
    ```

### Optional dependency groups

| Extra | Installs | When to use |
| --- | --- | --- |
| `fast` | `triton` on Linux | CUDA inference with fused kernels |
| `test` | `pandas`, `pytest` | running the test suite and the DataFrame examples |
| `all` | `test` | convenience alias |

## Verify the install

```python
from importlib.metadata import version

import torch
from lattice import LatticeClassifier, LatticeRegressor

print(version("hachure-lattice"))
print(torch.__version__, torch.cuda.is_available())
print(LatticeClassifier().get_params()["n_estimators"])   # None selects the recipe at fit time
```

A first `fit` triggers the checkpoint download and prints nothing by default. To
watch progress, construct the estimator with `verbose=True`.

## Offline or air-gapped machines

Download `cls.ckpt` and/or `reg.ckpt` from
[the checkpoint repositories](../getting-started/checkpoints.md) on a connected
machine, copy them over, and point the estimator at the local file:

```python
clf = LatticeClassifier(model_path="/models/lattice/cls.ckpt")
```

With `model_path` set, no network access is attempted and `model_size` is ignored.

## Where checkpoints are cached

When `model_path` is omitted, the checkpoint is downloaded with `huggingface_hub`
and cached in the standard Hub cache (by default `~/.cache/huggingface/hub`).
The standard Hub environment variables therefore apply, for example:

```bash
export HF_HOME=/scratch/hf          # relocate the cache
export HF_HUB_OFFLINE=1             # fail fast instead of downloading
```

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'lattice'` | installed in a different interpreter | check `python -c "import sys; print(sys.executable)"` and reinstall with that interpreter |
| Download stalls on first `fit` | no access to the Hugging Face Hub | [Download from ModelScope](checkpoints.md#downloading-from-modelscope) and pass the file via `model_path` |
| `torch.OutOfMemoryError` during `predict` | too many rows, members or quantiles in flight | lower `batch_size`, set `offload_mode="cpu"`, or cap `LATTICE_TEST_CHUNK_CELLS` |
| `ValueError: The provided input X is one-dimensional` | a single feature passed as `(n,)` | reshape to `(n, 1)` |
| Very slow CPU prediction | the default ensemble is sized for GPUs | reduce `n_estimators`, or use `model_size="tiny"` |
| `ImportError` for Triton on macOS | `fast` extra is Linux-only | install without the extra |

# Lattice 1.1.2 for TabBioMed

Install this branch in a fresh environment. The package version remains 1.1.2. Record the Git commit with the run.

```sh
python -m pip install "hachure-lattice @ git+https://github.com/hachure-ai/Lattice.git@bench/tabbiomed-1.1.2"
```

For a Small-only entry, use these settings in the benchmark adapter. Fit on the concatenated training and validation splits and leave the test split untouched. Use one independent estimator per output for multi-target regression.

```python
from lattice.v1_1 import LatticeClassifier, LatticeRegressor

estimator = LatticeClassifier if is_classification else LatticeRegressor
model = estimator(
    model_size="small",
    n_estimators=8,
    random_state=42,
    categorical_indices=categorical_indices,
    kv_cache=False,
    device="cuda:0",
)
model.fit(X_fit, y_fit)
predictions = model.predict_proba(X_test) if is_classification else model.predict(X_test)
```

For Tiny, change only the size and keep the explicit eight members. Use the benchmark's class ordering and binary positive-class convention.

## Memory and reproducibility

The branch stages large uncached BF16 regression embeddings through pinned host memory when a single member's cell tensor including readouts exceeds 16 GiB. The trigger depends only on tensor dimensions. It requires CUDA inference with one member at a time. Smaller tables, classification and KV replay use the original path.

On QM9 the encoder retains all 112,175 context rows and 841 features. Column attention reads every row of each feature stripe. Row attention reads every feature of each row block. The scheduler preserves the reference kernel batch boundaries for the tested A100 configuration. The code does not change the CUDA process limit or set environment variables. Allow enough host memory for about 19 GiB of pinned activations plus the dataset, preprocessing and model. Use one process per GPU. Host transfers increase runtime, especially with concurrent jobs.

For the tested configuration, set `PYTORCH_ALLOC_CONF=expandable_segments:True` before starting Python. Keep the default `SDM_CHUNK_MEMORY_FRACTION`. Bitwise comparisons require the same device and software stack. A capped A100 is a simulation of a memory limit, and other GPUs can select different kernels.

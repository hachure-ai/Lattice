# Inference performance

Every knob on this page exists because in-context prediction has an unusual cost
profile: the support set is re-read on every call, and the bill scales with
`support rows × ensemble members × query rows × quantile levels`. Understanding which
factor you are trading against which is most of performance tuning.

## Where the time and memory go

| Stage | Grows with | Controlled by |
| --- | --- | --- |
| Column embedding | rows × columns × embedding width | `offload_mode`, `LATTICE_INFER_CHUNK_CELLS` |
| Row interaction | rows² within a member | ensemble size, member batching |
| In-context learning | support rows × query rows | `kv_cache`, `batch_size` |
| Quantile decoding | query rows × quantile levels | `alphas`, `output_type` |

The column-embedding tensor, of shape `(batch, rows, columns, embed_dim)`, is usually
the peak allocation. That is why offloading and cell budgets target it first.

## Device

```python
clf = LatticeClassifier()                 # CUDA when available, else CPU
clf = LatticeClassifier(device="cpu")     # force CPU
clf = LatticeClassifier(model_version="1.0", device="mps")     # Apple Silicon, must be explicit
```

A fitted estimator can be moved without refitting:

```python
clf.set_inference_device("cuda")          # weights, inference config and cache follow
```

CPU prediction and CUDA prediction without AMP upcast the KV cache to `float32`. Moving
a cache built under AMP therefore costs memory, and Lattice warns once when it happens.

## Batching

`batch_size` is the number of ensemble members processed per forward pass.

| Value | Behaviour |
| --- | --- |
| integer (default `8`) | fixed number of members per pass; KV cache stays on the device |
| `None` | all members in one pass — fastest, highest peak memory |
| `"auto"` | sizes batches from available device memory, retries smaller batches on OOM, stages KV from pinned host memory |

`"auto"` is the right choice when you do not know the memory budget in advance, and it
is what enables the residency logic below.

## KV cache

By default the support set is re-encoded on every `predict` call. Caching changes that:

```python
reg = LatticeRegressor(kv_cache=True)
reg.fit(X_train, y_train)
for batch in batches:
    reg.predict(batch)        # support set is not re-encoded
```

| `kv_cache` | What is cached | Memory | Speed |
| --- | --- | --- | --- |
| `False` | nothing | lowest | support set re-encoded per call |
| `True` / `"kv"` | column-embedding and ICL key/value projections | highest | fastest repeated prediction |
| `"repr"` | column-embedding projections and row-interaction outputs | about 24× lower for the ICL part than `"kv"` | re-runs the ICL transformer per call |

The cache is built during `fit`, keeps whatever dtype the forward pass produced
(`float16` under AMP, otherwise `float32`), and is stored per normalization branch.
A resident cache is roughly twice as fast as recomputation on small test sets; the
tradeoff is memory proportional to support rows.

For Lattice 1.0 on CUDA, `kv_cache_device` controls placement with `batch_size="auto"`.

- `"auto"` (default) keeps KV on the GPU when it fits a quarter of the reclaimable
  memory, otherwise in pinned host memory staged per batch,
- `"cpu"` always stages from host memory — slower on small tables, predictable on big
  ones.

For Lattice 1.1, use `kv_cache_device="cpu"` to keep the fitted KV on the host.
During CUDA fitting, each member batch writes directly into the final host
cache. If pinned memory is available, each prediction prefetches layers on a
separate CUDA stream. Two GPU buffers alternate between ICL layers so the
ensemble keeps its original shape. For a query split into several chunks,
prediction can reuse a temporary copy across chunks if it fits within half
the available GPU budget. Each request releases its device copies on return.
The default `"auto"` retains the existing device placement.

```python
clf = LatticeClassifier(model_version="1.1", kv_cache=True, kv_cache_device="cpu")
```

!!! tip "When not to cache"
    Caching pays off after the second prediction on the same support set. If you fit
    once and predict once, it only adds `fit` time and memory. Hierarchical many-class
    classification beyond the model's class limit also requires `kv_cache=False`.

## Mixed precision and Flash Attention

`use_amp` and `use_fa3` accept `True`, `False` or `"auto"`. The automatic heuristic
looks only at support-set size:

| Regime | AMP | FA3 |
| --- | --- | --- |
| Small (`n < 1024` and `features < 60`) | off | off |
| Medium (`n < 10240`) | on | off |
| Large (`n >= 10240`) | on | on |

The rationale is that AMP overhead dominates on tiny tables, and FA3 only pays for
itself at scale on Hopper GPUs. When `use_amp=False` is set explicitly and the table is
not small, FA3 is enabled as the fallback accelerator.

```python
clf = LatticeClassifier(model_version="1.0", use_amp=False, use_fa3=False)   # maximum numerical fidelity
```

FA3 requires a Hopper GPU (sm90), CUDA 12.3 or newer, and a `flash_attn_interface`
built from the `hopper/` sources of FlashAttention. On other hardware the flag is
simply inert.

For evaluation harnesses that must reproduce a specific precision regime, the
environment variable `LATTICE_AMP=0` or `LATTICE_AMP=1` overrides the resolved
decision regardless of what the constructor says.

## Offloading

`offload_mode` controls where the column-embedding outputs live:

```python
clf = LatticeClassifier(model_version="1.0", offload_mode="cpu")                       # host memory
clf = LatticeClassifier(model_version="1.0", offload_mode="disk", disk_offload_dir="/scratch/lattice")
```

| Value | Meaning |
| --- | --- |
| `"auto"` | offload to CPU, then disk, when the estimated output does not fit |
| `"gpu"` / `False` | keep everything on the device; fastest, most fragile |
| `"cpu"` / `True` | pinned host memory when the tensor is under the pinned budget |
| `"disk"` | memory-mapped files; requires `disk_offload_dir` |

`offload_mode` only touches the column-embedding stage. Per-stage control, including
disk flush sizes and dtype overrides for the mapped files, is available through
[`InferenceConfig`](../reference/inference-config.md).

## Cell budgets

Two independent budgets cap how much work is in flight:

| Budget | Default | Applies to | Override |
| --- | --- | --- | --- |
| `max_batch_cells` | 2,000,000 cells | one transformer sub-batch in inference | `LATTICE_INFER_CHUNK_CELLS` |
| test chunk cells | 2,000,000 cells | rows × features of one cached test forward | `LATTICE_TEST_CHUNK_CELLS` |

```bash
# four times more rows per forward pass, if memory allows
export LATTICE_TEST_CHUNK_CELLS=8000000

# disable test chunking entirely
export LATTICE_TEST_CHUNK_CELLS=0
```

Chunking is not bit-identical to an unchunked run: matrix reduction order depends on
the batch shape, which shows up as differences around `1e-3` in probabilities at
reduced precision and around `1e-6` in float32. If you are chasing a last-digit
regression, pin the budget rather than letting the default float.

## CPU threading

`n_jobs` sets the PyTorch thread count for the duration of a prediction:

```python
clf = LatticeClassifier(device="cpu", n_jobs=4)    # four threads
clf = LatticeClassifier(device="cpu", n_jobs=-1)   # all logical cores
```

Positive values are clamped to the logical core count, negative values follow
`max(1, logical_cores + 1 + n_jobs)`. The previous thread count is restored after the
call. `n_jobs` does not parallelise across datasets — for a sweep, run one process per
GPU and keep `n_jobs` modest.

## Practical presets

=== "Laptop, quick look"

    ```python
    LatticeClassifier(model_size="tiny", device="cpu", n_estimators=4)
    ```

=== "Single GPU, repeated scoring"

    ```python
    LatticeRegressor(
        device="cuda",
        kv_cache=True,
        kv_cache_device="auto",
        batch_size="auto",
    )
    ```

=== "One-shot fit and predict"

    ```python
    LatticeRegressor(device="cuda", kv_cache=False, batch_size=None)
    ```

=== "Table too big for VRAM"

    ```python
    LatticeClassifier(
        device="cuda",
        batch_size="auto",
        model_version="1.0",
        offload_mode="cpu",
        kv_cache="repr",
    )
    ```

!!! warning "Measure the second call"
    The first prediction after `fit` pays kernel selection, fast-path self-checks and
    any cache staging. Time the second call onward, and keep `verbose=True` while you
    are tuning so the chosen AMP/FA3 regime and batch sizes are visible.

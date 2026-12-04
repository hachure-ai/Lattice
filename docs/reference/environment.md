# Environment variables

Environment variables exist for cases where the constructor is not reachable: a
benchmark harness that clones estimators, a shared node where the memory budget is
fixed, or an evaluation that must reconcile against a reference run. Everything here
has a constructor or configuration equivalent; prefer that when you can.

## Execution and precision

| Variable | Default | Effect |
| --- | --- | --- |
| `LATTICE_AMP` | unset | `0` or `1` overrides the resolved AMP decision, including `use_amp="auto"`. Intended for evaluation accounting. |
| `LATTICE_FASTPATH` | `auto` | `0`, `off`, `false` or `disabled` turns off the CUDA fast-path kernels. |
| `LATTICE_FASTPATH_KV` | `1` | `0`/`off` keeps a KV-cached fit on the eager encoder. |
| `LATTICE_FASTPATH_BANK_FRACTION` | `0.5` | fraction of memory the attention-residual kernel bank may occupy. |
| `LATTICE_FUSED` | `0` | `1` requests extra fusions on the uncached AMP path, after a device self-test. |
| `LATTICE_GPU_MEM_PROBE` | `cached` | `flush` (or `empty_cache`) empties the allocator cache before probing free memory, which makes offload decisions more conservative but slower. |

```bash
# Reproduce a float32 reference run on a GPU that would otherwise use AMP
LATTICE_AMP=0 python evaluate.py

# Rule out a fast-path numerical issue on this GPU
LATTICE_FASTPATH=0 python reproduce.py
```

## Memory budgets

| Variable | Default | Effect |
| --- | --- | --- |
| `LATTICE_INFER_CHUNK_CELLS` | `2000000` | default `max_batch_cells` for one transformer sub-batch |
| `LATTICE_TEST_CHUNK_CELLS` | `2000000` | cells (`rows × features`) of one cached test forward; `0` disables chunking |
| `LATTICE_MAX_BATCH_ROWS` | `49152` | row budget used when sizing automatic member batches |
| `LATTICE_MAX_BATCH_CELLS` | `8388608` | cell budget used when sizing automatic member batches |

These four numbers are the usual fix for a `torch.OutOfMemoryError` that survives a
smaller `batch_size`. Lower them, then raise `batch_size` back up if headroom appears.

```bash
export LATTICE_TEST_CHUNK_CELLS=500000     # smaller test forwards
export LATTICE_MAX_BATCH_ROWS=16384        # smaller member batches
```

## Caching

| Variable | Default | Effect |
| --- | --- | --- |
| `LATTICE_KV_CACHE` | `0` | `1` enables `kv_cache` for estimators constructed without the argument — useful for harnesses that clone a fixed estimator spec. |
| `LATTICE_NO_STATE_CACHE` | unset | `1` disables the process-level checkpoint and device-state caches, so every `fit` re-reads and re-deserializes the file. |

`LATTICE_KV_CACHE` is a blunt instrument: it turns caching on for every fit, including
one-shot predictions where the cache only costs memory. `LATTICE_NO_STATE_CACHE=1` is
what you want when measuring cold-start cost or when a shared node has little page
cache to spare.

## Hub configuration

Checkpoint downloads are handled by `huggingface_hub`, so its own variables apply:

```bash
export HF_HOME=/scratch/hf          # relocate the cache
export HF_HUB_OFFLINE=1             # refuse network access
export HF_TOKEN=hf_...              # only needed for gated repositories
```

## Order of precedence

For any given decision, the resolution order is:

1. explicit constructor argument (`use_amp=False`, `batch_size=4`, …),
2. environment override (`LATTICE_AMP`, `LATTICE_KV_CACHE`, …),
3. automatic heuristic (size-based AMP/FA3 selection, adaptive batching),
4. built-in default.

`LATTICE_AMP` is the one deliberate exception: it overrides the constructor, because it
exists to make a run reproducible regardless of how the estimator was configured.

## Debugging checklist

| Problem | Variable to try |
| --- | --- |
| Results differ from a reference run | `LATTICE_AMP=0`, then pin `LATTICE_TEST_CHUNK_CELLS` |
| Suspect a fused kernel | `LATTICE_FASTPATH=0` |
| Out of memory during prediction | `LATTICE_TEST_CHUNK_CELLS`, `LATTICE_MAX_BATCH_ROWS` |
| Fits are slower than expected in a loop | unset `LATTICE_NO_STATE_CACHE`, or enable `LATTICE_KV_CACHE=1` |
| Need deterministic memory headroom reporting | `LATTICE_GPU_MEM_PROBE=flush` |

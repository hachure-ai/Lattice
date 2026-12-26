# FAQ

## Is Lattice trained on my data?

No. `fit` encodes the table, builds ensemble views and loads a frozen checkpoint. The
support set is consumed as context during the forward pass; no gradient step touches
your labels. That is why `fit` takes seconds on a table that would need minutes for a
gradient-boosted model, and why `predict` costs more than you might expect.

## Why is `fit` fast and `predict` slow?

The cost moved. Prediction runs the full ensemble — every member re-reads the support
set unless `kv_cache=True`. If you predict once per fit, this is a fair trade. If you
score many batches with one fitted estimator, enable the cache: see
[Inference performance](../guide/performance.md#kv-cache).

## Do I need a GPU?

No. CPU inference works and is the default on machines without CUDA. A GPU is worth it
when the support set is large or when you score many batches. For CPU work, prefer
`model_size="tiny"` and a smaller `n_estimators`.

## Which checkpoint should I use?

`model_size="default"` (~38M) for reported results, `"tiny"` (~10M) for CPU inference,
tight memory or fast iteration. The tiny checkpoint gives up roughly 5–6% relative Elo
on the large suites. See [Checkpoints](../getting-started/checkpoints.md).

## Why can't I `pip install lattice`?

The PyPI name `lattice` belongs to an unrelated project. Install the release wheel
today, or `hachure-lattice` once it is published. The import name stays `lattice` either
way. The full analysis is in [Packaging and PyPI](packaging.md).

## How do I run completely offline?

Download a [checkpoint](../getting-started/checkpoints.md) from Hugging Face or
[ModelScope](../getting-started/checkpoints.md#downloading-from-modelscope) on a
connected machine. Copy the file to the offline machine and pass its path.

```python
clf = LatticeClassifier(model_path="/models/lattice/cls.ckpt")
```

With `model_path` set, no network call is attempted. `HF_HUB_OFFLINE=1` makes a
misconfigured machine fail fast instead of hanging.

## Why do two runs disagree in the last digits?

Floating-point reduction order depends on batch shape and device. The estimator
advertises `non_deterministic=True` for this reason. Fix `random_state`, fix
`batch_size`, and pin `LATTICE_TEST_CHUNK_CELLS` if you need run-to-run stability;
expect agreement to numerical precision, not bit-identity.

## Can I fine-tune the model?

This release exposes inference only: in-context prediction with frozen weights. There is
no `partial_fit` and no training entry point.

## How do I predict several targets at once?

Use [Lattice-MT](https://github.com/hachure-ai/Lattice-MT), the multi-target sibling of
this repository. It handles joint prediction of classification and regression targets
from the same feature table.

## How do I get prediction intervals?

```python
low, high = reg.predict(X_test, output_type="quantiles", alphas=[0.05, 0.95]).T
```

Quantiles come from the model's predictive distribution. Validate coverage on held-out
data before reporting a nominal level; see
[Regression](../guide/regression.md#quantiles-and-prediction-intervals).

## Does Apple Silicon (MPS) work?

Yes, but it must be requested explicitly: `device="mps"`. Caches stored in reduced
precision are upcast to `float32` on MPS, with a one-time warning. CPU remains the safer
default for very wide tables on a laptop.

## Why were my `datetime` columns dropped?

The encoder selects numeric and categorical/boolean columns and reports the rest when
`verbose=True`. Expand timestamps into numeric features (epoch seconds, day of week,
cyclical encodings) before fitting. `InputSchema` can still validate the original
`datetime` column at the boundary.

## How many rows can it handle?

There is no hard row limit, only a memory limit. Cost grows with support rows × members ×
query rows. For tables that do not fit, combine `offload_mode="cpu"` or `"disk"` with
`kv_cache="repr"` and a smaller `n_estimators`. See
[Inference performance](../guide/performance.md).

## What about `sample_weight` or custom metrics?

`fit` accepts `(X, y)` only. For weighted evaluation, score the predictions yourself;
for weighted training, subsample the support set instead. Custom metrics work through
scikit-learn's `scoring` argument wherever a scorer is accepted.

## Is the model deterministic across hardware?

No. CUDA kernels, AMP and FA3 are selected per device and change reduction order. That
is fine for reported metrics and awkward for golden-file tests. Store predictions with
tolerance, or force `LATTICE_AMP=0` and `LATTICE_FASTPATH=0` in a regression test.

## Where do I report a bug?

Open an issue at
[hachure-ai/Lattice/issues](https://github.com/hachure-ai/Lattice/issues) with the
version, the checkpoint, the device, and a minimal snippet. If the problem is about the
documentation, say which page and what you expected to find.

## How do I contribute to these docs?

See [Contributing](contributing.md). The short version: `pip install -r
requirements-docs.txt`, `mkdocs serve`, and keep changes under `docs/`.

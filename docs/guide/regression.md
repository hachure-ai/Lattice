# Regression

```python
from lattice import LatticeRegressor

reg = LatticeRegressor()
reg.fit(X_train, y_train)
y_pred = reg.predict(X_test)
```

The target is standardized internally and predictions are returned in the original
units. Like the classifier, `fit` only prepares the support set; no weights change.

## Constructor reference

Regression defaults to 1.0. Use it for the quantile and prediction interval
examples below. With `model_version="1.1"`, Small uses eight members and Tiny
uses four by default or eight with `n_estimators=8`. The 1.1 inference path
averages the regression head's 999 outputs across quantiles and members.
It returns only the mean and rejects requests for quantiles or intervals.

| Parameter | Default | What it does |
| --- | --- | --- |
| `model_version` | `"auto"` | detect local weights or download 1.0 |
| `n_estimators` | `None` | 4 for 1.1 Tiny, 8 otherwise |
| `norm_methods` | `None` | preprocessing branches; `None` selects the Lattice recipe |
| `preprocessing` | `"auto"` | `"auto"`, `"lattice"` or `"legacy"` |
| `ensemble_mode` | `"global"` | permutation pairs are drawn before branch assignment |
| `feat_shuffle_method` | `"latin"` | feature permutation strategy |
| `outlier_threshold` | `3.0` | z-score above which values are clipped |
| `categorical_indices` | `None` | categorical columns for NumPy input |
| `batch_size` | `8` | members processed per forward pass |
| `kv_cache` | `False` | cache support-set projections |
| `kv_cache_device` | `"auto"` | KV residency policy on CUDA |
| `model_size` | `"default"` | `"default"` or `"tiny"` |
| `model_path` | `None` | local checkpoint; disables downloads |
| `device` | `None` | `"cuda"`, `"cpu"`, `"mps"` or `torch.device` |
| `use_amp` | `"auto"` | mixed precision on/off, or size-based heuristic |
| `use_fa3` | `"auto"` | Flash Attention 3 on/off, or size-based heuristic |
| `offload_mode` | `"auto"` | where column embeddings live |
| `disk_offload_dir` | `None` | directory for memory-mapped offloading |
| `random_state` | `"auto"` | 42 for 1.0 and 0 for 1.1, or pass an explicit integer |
| `n_jobs` | `None` | PyTorch CPU threads |
| `verbose` | `False` | print inference details |
| `inference_config` | `None` | fine-grained per-stage configuration |

A regressor has no `class_shuffle_method`, `average_logits`, `softmax_temperature` or
`support_many_classes`: those exist to handle label ambiguity in classification.

## Quantiles and prediction intervals

The regressor models a distribution over the target, so a point prediction is a
summary rather than the whole answer:

```python
mean   = reg.predict(X_test)
median = reg.predict(X_test, output_type="median")

q10, q90 = reg.predict(X_test, output_type="quantiles", alphas=[0.1, 0.9]).T
```

`output_type` accepts:

| Value | Returns | How it is produced |
| --- | --- | --- |
| `"mean"` | `(n_samples,)` | mean over the predicted quantile grid |
| `"median"` | `(n_samples,)` | the 0.5 quantile of the predicted distribution |
| `"quantiles"` | `(n_samples, len(alphas))` | requested levels, interpolated from the distribution |
| `"raw_quantiles"` | `(n_samples, n_levels)` | the model's raw quantile outputs, before resampling |
| `"variance"` | `(n_samples,)` | variance across the quantile grid |

`alphas` defaults to `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]` and the returned
columns follow the order you request. Ask for several outputs at once and you get a
dictionary instead of an array:

```python
out = reg.predict(X_test, output_type=["mean", "quantiles"], alphas=[0.05, 0.5, 0.95])
out["mean"].shape          # (n_test,)
out["quantiles"].shape     # (n_test, 3)
```

Prediction intervals are formed by subtracting two quantile columns; nothing extra
is needed:

```python
low, high = reg.predict(X_test, output_type="quantiles", alphas=[0.05, 0.95]).T
width = high - low
```

!!! tip "Intervals are approximate"
    Quantiles come from the model's discretized predictive distribution and the
    ensemble average. They are well suited to ranking candidates and to flagging
    uncertain rows, but they are not guaranteed to be calibrated at a nominal level.
    Validate coverage on held-out data before reporting a nominal interval.

## Ensemble behaviour

Regression ensembles combine normalization and feature-shuffle views only; there is
no label axis. In the Lattice preprocessing path, each member's target transform is
inverted, the member quantiles are sorted, the extremes are trimmed (20% of members
at each end, so one member out of eight) and the survivors are averaged. That trim is
what keeps a single badly scaled member from widening the whole interval.

`n_estimators` is an upper bound. Datasets with very few features produce fewer
distinct views, and the effective ensemble size shrinks accordingly. This is visible
in the KV cache: `model_kv_cache_` is keyed by normalization method, and members
that collapse to the same view share a cache entry.

## Choosing between mean and median

`"mean"` is the default because it minimizes squared error. For skewed targets, or
when a single outlier should not pull the prediction, `"median"` is the more robust
summary. Both are derived from the same forward pass, so switching costs nothing
beyond the call.

## Diagnostics worth running

```python
from sklearn.metrics import mean_absolute_error, r2_score

pred = reg.predict(X_test)
print(r2_score(y_test, pred), mean_absolute_error(y_test, pred))

# where is the model least certain?
low, high = reg.predict(X_test, output_type="quantiles", alphas=[0.1, 0.9]).T
spread = high - low
print(spread.mean(), spread.max())
```

A high R² with a very wide spread usually means the support set is too small or the
target is intrinsically noisy. A narrow spread with poor R² is the more dangerous
pattern: the model is confident and wrong, which usually points at a covariate shift
between `fit` and `predict`, or at a label leak.

## Common pitfalls

- **One-dimensional `X` is rejected.** Reshape `(n,)` to `(n, 1)`.
- **`alphas` only applies to `"quantiles"`.** It is ignored for `"mean"`,
  `"median"`, `"variance"` and `"raw_quantiles"`.
- **A list `output_type` returns a dict**, even when it contains a single key.
- **Do not scale `y` yourself.** The estimator standardizes internally and returns
  predictions on the scale you passed in.

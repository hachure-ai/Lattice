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

The default download is 1.1 Small with eight members. For Tiny, use
`model_size="tiny"` for four members or add `n_estimators=8` for eight.
Both sizes support all outputs below with and without a KV cache.
Select `model_version="1.0"` for configurable preprocessing, manual batching,
offloading or fine-tuning. Local checkpoints are detected automatically.

| Parameter | Default | What it does |
| --- | --- | --- |
| `model_version` | `"auto"` | detect local weights or download 1.1 |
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
| `"raw_quantiles"` | `(n_samples, n_levels)` | the aggregated grid before interpolation |
| `"variance"` | `(n_samples,)` | variance across the quantile grid |

`alphas` defaults to `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]` and the returned
columns follow the order you request. Ask for several outputs at once and you get a
dictionary instead of an array:

```python
out = reg.predict(X_test, output_type=["mean", "quantiles"], alphas=[0.05, 0.5, 0.95])
out["mean"].shape          # (n_test,)
out["quantiles"].shape     # (n_test, 3)
```

Use the lower and upper quantiles as interval endpoints. Their difference is
the interval width. For a central 90% prediction interval, use the following levels.

```python
low, high = reg.predict(X_test, output_type="quantiles", alphas=[0.05, 0.95]).T
width = high - low
```

For split conformal calibration, reserve labeled calibration rows that were
excluded from fitting. The wrapper returns a two-column array of lower and
upper bounds.

```python
from lattice.prediction.conformal import ConformalRegressor

calibrated = ConformalRegressor(reg, coverage=0.9).calibrate(X_cal, y_cal)
bounds = calibrated.predict_interval(X_test)
```

!!! tip "Intervals are approximate"
    Quantiles come from the model's discretized predictive distribution and the
    ensemble average. They are well suited to ranking candidates and to flagging
    uncertain rows, but they are not guaranteed to be calibrated at a nominal level.
    Validate coverage on held-out data before reporting a nominal interval.

## Ensemble behaviour

The standard 1.0 and 1.1 recipes first undo each member's target sign and
standardization, then sort its 999 values in ascending order. At each level
they discard `floor(0.2 × members)` values from each end and average the
rest. Eight members contribute the middle six. Four contribute all four.

Earlier 1.1 builds averaged all outputs directly. The trimmed eight-member
mean can therefore change. The point prediction now equals the mean of
the returned grid up to floating-point rounding.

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
- **A single requested output returns an array**, including a one-element list. Multiple outputs return a dictionary.
- **Do not scale `y` yourself.** The estimator standardizes internally and returns
  predictions on the scale you passed in.

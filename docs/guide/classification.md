# Classification

```python
from lattice import LatticeClassifier

clf = LatticeClassifier()
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)
```

`fit` does not optimize weights. It encodes the feature table, fits the ensemble
generator that produces transformed views, loads the frozen checkpoint, and
optionally pre-computes KV caches for the support set. The learning happens inside
the in-context forward pass at prediction time.

## Constructor reference

| Parameter | Default | What it does |
| --- | --- | --- |
| `n_estimators` | `8` | number of ensemble members |
| `norm_methods` | `None` | preprocessing branches; `None` selects the Lattice recipe |
| `preprocessing` | `"auto"` | `"auto"`, `"lattice"` or `"legacy"` |
| `ensemble_mode` | `"global"` | `"global"` draws permutation pairs before assigning branches |
| `feat_shuffle_method` | `"latin"` | feature permutation strategy |
| `class_shuffle_method` | `"shift"` | label permutation strategy |
| `outlier_threshold` | `4.0` | z-score above which values are clipped |
| `softmax_temperature` | `None` | resolved to `1.0` (Lattice) or `0.9` (legacy) |
| `average_logits` | `True` | average member logits instead of probabilities |
| `support_many_classes` | `True` | mixed-radix ensembling for many-class problems |
| `categorical_indices` | `None` | categorical columns for NumPy input |
| `batch_size` | `8` | members processed per forward pass |
| `kv_cache` | `False` | cache support-set projections; `True`, `"kv"` or `"repr"` |
| `kv_cache_device` | `"auto"` | keep KV on GPU when it fits, else pinned host memory |
| `model_size` | `"default"` | `"default"` or `"tiny"` |
| `model_path` | `None` | local checkpoint; disables downloads |
| `device` | `None` | `"cuda"`, `"cpu"`, `"mps"` or `torch.device` |
| `use_amp` | `"auto"` | mixed precision on/off, or size-based heuristic |
| `use_fa3` | `"auto"` | Flash Attention 3 on/off, or size-based heuristic |
| `offload_mode` | `"auto"` | where column embeddings live: `"auto"`, `"gpu"`, `"cpu"`, `"disk"` |
| `disk_offload_dir` | `None` | directory for memory-mapped offloading |
| `random_state` | `42` | seed for view generation |
| `n_jobs` | `None` | PyTorch CPU threads |
| `verbose` | `False` | print inference details |
| `inference_config` | `None` | fine-grained per-stage configuration |

!!! note "Classifier and regressor defaults differ"
    `outlier_threshold` is `4.0` for classification and `3.0` for regression. Both
    are documented in the [API reference](../reference/api.md), where the resolved
    values are also visible.

## Probabilities and scores

`predict_proba` returns an `(n_samples, n_classes)` array whose columns follow
`classes_`. The aggregation path is:

1. each ensemble member produces logits over the (possibly shuffled) class order,
2. labels are un-shuffled and the member outputs are averaged,
3. with `average_logits=True` the averaged logits pass through
   `softmax(logits / τ)`, where `τ` is `softmax_temperature`,
4. the result is renormalized to sum to one.

Setting `average_logits=False` averages probabilities instead, which discounts
over-confident members but is usually less well calibrated. Lowering
`softmax_temperature` sharpens the distribution; raising it flattens it.

`decision_function` returns the unbounded scale instead:

```python
scores = clf.decision_function(X_test)
# binary:      shape (n_samples,), positive scores favour classes_[1]
# multiclass:  shape (n_samples, n_classes), ordered like classes_
```

With `average_logits=True` these are the ensemble-averaged logits before the softmax.
With `average_logits=False` they are log-probabilities. Both are useful as inputs to
attribution methods such as Shapley values.

## Ensemble design

The ensemble is what turns a single in-context forward pass into a stable predictor.
Three axes are combined:

- **Normalization branch** — `norm_methods` selects transformations such as
  `"none"`, `"power"`, `"quantile"`, `"robust"`, `"asinh"`, or `<method>_svd`.
  With `norm_methods=None` and `preprocessing="auto"`, the Lattice recipe cycles
  through `none`, `power`, `robust` and rank views, adds category-count features and
  numerical sign flips, and caps each view at 500 features.
- **Feature order** — `feat_shuffle_method` shuffles columns (`"latin"` by default,
  `"shift"`, `"random"`, `"none"`), which prevents the model from depending on an
  arbitrary column order.
- **Label order** — `class_shuffle_method` shifts or permutes class labels so that
  the class index carries no information.

`n_estimators` is an upper bound, not a promise: when a dataset has very few
features or classes, fewer distinct views exist and the effective ensemble shrinks.
[Ensembles and transforms](preprocessing.md) explains each axis in depth.

## Many classes

`support_many_classes=True` enables mixed-radix column ensembling and hierarchical
classification, which is required once the number of classes exceeds the model's
`max_classes`. With the flag disabled, an overly wide label space raises a
`ValueError` during `fit` instead of silently degrading.

## Reproducibility

The ensemble generator is seeded with `random_state`. The estimator advertises
itself as non-deterministic through scikit-learn's tags (`non_deterministic=True`),
because floating-point reduction order depends on batch shapes and device. Two runs
with the same seed on the same hardware agree to numerical precision, not
bit-for-bit; changing `batch_size` changes the last digits.

## Fitted attributes

| Attribute | Meaning |
| --- | --- |
| `classes_` | class labels in the order used by `predict_proba` |
| `n_classes_` | number of classes |
| `n_features_in_` | number of input columns |
| `n_samples_in_` | number of support rows |
| `feature_names_in_` | column names, when the input was a named DataFrame |
| `X_encoder_` | fitted dtype-aware encoder |
| `y_encoder_` | fitted `LabelEncoder` |
| `ensemble_generator_` | fitted view generator |
| `model_` | the loaded `LatticeModel` |
| `model_path_` | checkpoint that was loaded |
| `model_config_` | architecture metadata read from the checkpoint |
| `device_` | resolved inference device |
| `inference_config_` | resolved inference configuration |
| `cache_mode_` | `"kv"`, `"repr"` or `None` |
| `model_kv_cache_` | per-normalization caches, when enabled |

## Common pitfalls

- **Fitting inside a cross-validation loop is cheap; predicting is not.** Ten folds
  of `predict_proba` cost roughly ten times one pass. Enable `kv_cache=True` when
  the same support table is scored repeatedly.
- **Do not refit to "update" a model.** New data means a new support set and a new
  `fit`; there is no partial-fit path.
- **`n_jobs` controls PyTorch threads, not sklearn parallelism.** Passing
  `n_jobs=-1` to `GridSearchCV` starts processes that each hold a checkpoint; prefer
  `n_jobs=1` and parallelism inside the model.
- **Binary scores are signed.** `decision_function` returns one column, not two.

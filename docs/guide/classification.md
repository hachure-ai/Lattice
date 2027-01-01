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

Classification defaults to 1.1. Small uses eight members. Tiny uses four by
default or eight with `n_estimators=8`. Keep `kv_cache=False` above ten classes.
The 1.1 classifier uses fixed preprocessing and automatic batching. Select
`model_version="1.0"` for the configurable transforms, representation cache,
offloading and inference configuration in the table below. After fitting,
inspect `model_version_`, `n_estimators_` and `random_state_`.

| Parameter | Default | What it does |
| --- | --- | --- |
| `model_version` | `"auto"` | detect local weights or download 1.1 |
| `n_estimators` | `None` | 4 for 1.1 Tiny, 8 otherwise |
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
| `random_state` | `"auto"` | 42 for 1.0 and 0 for 1.1, or pass an explicit integer |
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
In 1.0 with `average_logits=False` they are log-probabilities. Both are useful as inputs to
attribution methods such as Shapley values.

## Ensemble design

Lattice 1.1 alternates standardization with a signed cube root followed by
standardization. The four-member Tiny recipe takes the first four views of
the eight-member recipe.

### Configurable views in 1.0

With `model_version="1.0"`, you can vary three aspects of the ensemble:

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

## Imbalanced classes

When only a small context fits in memory, proportional sampling can leave
very few examples of a rare class. `BalancedContext` shares the budget
across classes without replacement. For class counts of 4, 30 and 100,
a budget of 24 selects 4, 10 and 10 rows. Each class needs a slot. Ties
for extra slots follow sorted class order. A budget covering the entire
table keeps every real row.

```python
from lattice import LatticeClassifier
from lattice.adapt.prior_correction import PriorCorrectionClassifier
from lattice.context.balanced_context import BalancedContext

policy = BalancedContext(max_rows=512, random_state=42)
rows = policy.fit(X_train, y_train).select()
model = PriorCorrectionClassifier(LatticeClassifier(), context_selector=policy)
model.fit(X_train, y_train)
print(model.classes_, model.class_prior_, model.context_prior_)
proba = model.predict_proba(X_test)
```

`rows` contains sorted positions in the training table. The wrapper makes
a fresh selection on each fit and clones the classifier. To sample without
correcting probabilities, use `ContextBudgetClassifier` from
`lattice.context.context` with `sampling="balanced"`. Its default remains
`sampling="stratified"`.

Use unique row IDs in matching order when pairing indexed features,
labels and group identifiers. Use a separate group vector for repeated
observations of the same entity. Keep named feature columns in training
order at prediction time. Arrays are positional.

For each class the wrapper multiplies its predicted probability by
`class_prior_ / context_prior_` and normalizes each row. Both proportions
come from the training fold in fitted class order. The correction assumes
the feature distribution within each class stays the same and the training
proportions represent deployment. Check log loss on independent rows.
For binary classification the adjustment preserves score order but can
change decisions at a fixed threshold.

### Optional oversampling

Install `pip install 'hachure-lattice[smote]'` and pass
`oversampling="smote"` to `PriorCorrectionClassifier` to fill scarce
classes within the same budget. Synthetic rows replace surplus majority
rows, even when the budget covers the original table. `context_indices_`
lists retained real rows and `n_synthetic_` counts appended rows. Each
class that needs synthetic rows requires at least two real examples in
the current training fold. The neighbor count is capped at the smallest
such class size minus one. If a group split leaves a singleton, use real
rows only or choose a group-preserving split with enough training examples.

The sampler uses SMOTE for numeric tables, SMOTENC for mixed features and
SMOTEN for categorical tables. With native Lattice preprocessing, the
wrapper infers category positions from the retained real rows before
synthesis. Declare integer-coded categories with `categorical_indices`
(zero-based positions), especially with other estimators. Numeric columns
are scaled on the retained rows for neighbor search. Interpolation can produce
fractional values and change within-class distributions, which prior
correction cannot undo.

Split first, keeping related entities together and respecting time order.
Fit imputation inside each training fold before synthesis. Pass the whole
wrapper to `oof_predict` or an outer validation loop. Never resample before
splitting or use an internal validation split after synthesis. Avoid
additional samplers, class weighting and repeated prior correction.
The wrapper checks common validation and out-of-bag settings. Check any
custom estimator for hidden splits or sampling. For calibration, wrap
the entire classifier so that each calibration fold gets its own context.

The design follows [TabKit's imbalanced classification tools](https://github.com/LAMDA-Tabular/TabKit/blob/728c8180d57bb0fc22886045f31a03d593eb3739/docs/extensions/imbalanced-classification.md)
and [TabPFN's prior adjustment](https://github.com/PriorLabs/TabPFN/blob/711dba400013ee4e4a8f5e850c4399f7191882e8/src/tabpfn/downsample_correction.py).
See [imbalanced-learn's oversampling guide](https://imbalanced-learn.org/stable/over_sampling.html)
and [leakage examples](https://imbalanced-learn.org/stable/common_pitfalls.html#data-leakage).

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

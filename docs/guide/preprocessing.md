# Ensembles and transforms for Lattice 1.0

Lattice 1.1 uses [fixed recipes](../getting-started/checkpoints.md) with automatic batching.

A single in-context forward pass is sensitive to how a table is presented: column
order, column scale and class ordering all change the answer. Lattice averages over
many presentations instead of hoping one is "right". This page explains what those
presentations are and how to control them.

## Two preprocessing recipes

`preprocessing` selects the machinery:

| Value | Behaviour |
| --- | --- |
| `"auto"` (default) | Lattice recipe when `norm_methods is None` and `ensemble_mode="global"`; legacy recipe when `norm_methods` is given explicitly |
| `"lattice"` | force the Lattice recipe: `none`, `power`, `robust` and rank views, category-count features, sign flips, ≤500 features per view |
| `"legacy"` | force the previous recipe; with `norm_methods=None` it restores the `["none", "power"]` default |

The Lattice recipe fits its transformations on the support set only, applies them on
the model's device, and caps each view at 500 features so that wide tables stay
tractable.

```python
clf = LatticeClassifier(model_version="1.0")                        # Lattice recipe
clf = LatticeClassifier(model_version="1.0", norm_methods=["none"])   # legacy recipe, single branch
```

!!! note "Some features are recipe-specific"
    `mask_nan_features` (SHAP-style absent-feature masking) is only supported by the
    legacy generator without `asinh` or SVD branches. The Lattice recipe does not
    accept it.

## Normalization methods

`norm_methods` takes one method or a list. Each method becomes an ensemble branch.

| Method | Transform |
| --- | --- |
| `"none"` | standardization and outlier handling only |
| `"power"` | Yeo-Johnson power transform |
| `"quantile"` | map features to an approximately normal distribution |
| `"quantile_rtdl"` | quantile transform that adds noise to the training data before fitting |
| `"robust"` | scale by median and quantiles |
| `"asinh"` | median/IQR scaling followed by inverse hyperbolic sine |
| `<method>_svd` | append support-fitted SVD columns to that method |

Two behaviours are worth knowing:

- A single method does not magically become an ensemble. With one branch and
  `feat_shuffle_method="none"`, all members are near-duplicates.
- An `asinh` or SVD branch switches the whole run to type-aware preprocessing, where
  numeric transforms exclude categorical columns. Otherwise numeric transforms are
  applied to the already ordinal-encoded matrix.

## Feature order

`feat_shuffle_method` decides how columns are permuted between members:

| Value | Effect |
| --- | --- |
| `"latin"` (default) | Latin-square patterns; systematic coverage with few repeats |
| `"shift"` | circular shift of the column order |
| `"random"` | independent random permutations |
| `"none"` | original order; no shuffling |

`"none"` is only a good idea when the column order itself is meaningful and you want
the ensemble to respect it. Otherwise it removes one source of diversity.

## Label order (classification)

`class_shuffle_method` does for labels what feature shuffling does for columns:

| Value | Effect |
| --- | --- |
| `"shift"` (default) | circular shift of the class labels |
| `"latin"` | Latin-square label patterns |
| `"random"` | random label permutations |
| `"none"` | preserve the original label order |

Because members see different label orders, their outputs are un-shuffled before
averaging. A member's class axis is never silently misaligned with `classes_`.

## Outliers

`outlier_threshold` clips values whose z-score exceeds the threshold, so a single
extreme entry cannot dominate a view:

```python
clf = LatticeClassifier(model_version="1.0", outlier_threshold=4.0)   # classification default
reg = LatticeRegressor(model_version="1.0", outlier_threshold=3.0)    # regression default
```

Raising the threshold preserves more of the raw tail, at the cost of stability.
Lowering it makes the ensemble more robust to heavy tails but can erase genuine signal
in log-normal features.

## Permutation pairing

`ensemble_mode` controls how many distinct views exist:

- `"global"` (default) draws permutation pairs once and then assigns preprocessing
  branches, which avoids reusing the same column pair across branches.
- `"legacy"` restores the earlier cross-branch reuse policy, where each branch drew
  its own permutations.

For most users this is invisible. It matters when you compare results against a
previous release, or when a very small feature count makes views collapse.

## Sizing the ensemble

`n_estimators` is the requested member count; the delivered count can be smaller.
Small feature counts and few classes bound how many distinct views can be built, and
the Lattice recipe's 500-feature cap bounds how large each view gets.

```python
clf = LatticeClassifier(model_version="1.0", n_estimators=8)
clf.fit(X_train, y_train)
print(len(clf.ensemble_generator_.feature_shuffles_))   # branches actually built
print(len(clf.model_kv_cache_ or {}))                   # cache entries, if enabled
```

Cost scales roughly linearly with `n_estimators`: eight members cost about twice what
four cost, in both time and peak memory. Start at the default, then reduce only if
measurements demand it.

## Choosing a configuration

| Situation | Suggestion |
| --- | --- |
| Default tabular dataset | `LatticeClassifier(model_version="1.0")` with default 1.0 settings |
| Heavy-tailed numeric features | keep `"robust"` in the branch list |
| Many constant or near-constant columns | lowering `n_estimators` rarely hurts |
| Reproducing an earlier result | pin `preprocessing="legacy"` and `ensemble_mode="legacy"` |
| Wide tables (hundreds of columns) | expect the 500-feature view cap to bind; reduce `n_estimators` if memory is tight |
| Need SHAP-style feature masking | `preprocessing="legacy"`, no `asinh`/SVD branch |

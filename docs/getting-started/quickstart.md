# Quickstart

Every example below runs on CPU with the released checkpoints. The first `fit`
downloads a checkpoint (roughly 150 MB for the default model, 40 MB for
`model_size="tiny"`); later runs reuse the local cache.

Use the [source installation](installation.md) for these defaults.
Classification and regression download 1.1 Small (8 members). For Tiny, use
`LatticeClassifier(model_size="tiny")` for 4 members or add `n_estimators=8`.
Set `model_version="1.0"` to load an earlier checkpoint. [Compare checkpoints](checkpoints.md).

## Classification

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)

clf = LatticeClassifier()                 # 8 ensemble members, default checkpoint
clf.fit(X_train, y_train)                 # no gradient updates

proba = clf.predict_proba(X_test)         # shape (n_test, n_classes)
labels = clf.predict(X_test)              # shape (n_test,)
scores = clf.decision_function(X_test)    # (n_test,) for binary, else (n_test, n_classes)

print(clf.classes_, proba.shape, clf.score(X_test, y_test))
```

`classes_` follows the labels seen during `fit`, and the columns of `predict_proba`
follow the same order.

## Regression

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from lattice import LatticeRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

reg = LatticeRegressor()
reg.fit(X_train, y_train)

pred = reg.predict(X_test)                                   # mean of the predictive distribution
low, high = reg.predict(X_test, output_type="quantiles", alphas=[0.1, 0.9]).T

print(f"R2={r2_score(y_test, pred):.3f}")
print(f"80% interval width: {np.mean(high - low):.1f}")
```

Both versions support the same prediction outputs. Use `output_type` to select
`"mean"`, `"median"`, `"quantiles"`, `"raw_quantiles"` or `"variance"`, and
`alphas` to choose the quantile levels. See
[Regression](../guide/regression.md#quantiles-and-prediction-intervals).

## DataFrames, categories and missing values

For pandas input, dtypes decide which columns are categorical, so nothing needs to
be declared:

```python
import numpy as np
import pandas as pd

from lattice import LatticeClassifier

train = pd.DataFrame({
    "age": [34, 51, 23, 47, 29, 62],
    "plan": pd.Categorical(["free", "pro", "free", "team", "pro", "team"]),
    "churned": [0, 1, 0, 1, 0, 1],
})
clf = LatticeClassifier()
clf.fit(train.drop(columns="churned"), train["churned"])

incoming = pd.DataFrame({
    "age": [41, np.nan, 58],
    "plan": pd.Categorical(["team", "free", "enterprise"]),   # unseen level
})
print(clf.predict_proba(incoming))
```

With NumPy arrays, declare the categorical columns yourself:

```python
clf = LatticeClassifier()
clf.categorical_indices = [2, 7]     # zero-based column positions
clf.fit(X_train, y_train)
```

Missing values, including columns that are entirely missing in the query batch, are
handled by the fitted encoder. Details and edge cases live in
[Data and preprocessing](data.md).

## Reuse one fit across many batches

`kv_cache=True` encodes the support set once and reuses it, which pays off when the
same fitted estimator scores many incoming batches:

```python
reg = LatticeRegressor(kv_cache=True)
reg.fit(X_train, y_train)

for batch in np.array_split(X_test, 4):
    print(reg.predict(batch).shape)
```

The cache stores float16 tensors when AMP is active and float32 otherwise. Use
`kv_cache_device="cpu"` to keep the 1.1 cache on the host. The `"repr"` cache requires 1.0. See
[Inference performance](../guide/performance.md#kv-cache).

## Save, ship, reload

```python
clf.save("artifacts/churn.lattice")          # pickle-compatible
restored = LatticeClassifier.load("artifacts/churn.lattice", device="cpu")
assert (restored.predict_proba(X_test) == clf.predict_proba(X_test)).all()
```

Saved artifacts keep the training data by default, because in-context prediction
needs either the support table or its cached projections. For a smaller,
privacy-preserving file, fit with `kv_cache=True` and save with
`save_training_data=False`. See [Saving and loading](../guide/persistence.md).

## Next steps

<div class="grid cards" markdown>

-   **Tune it**

    ---

    [Classification](../guide/classification.md) and
    [Regression](../guide/regression.md) walk through every constructor argument.

-   **Make it fast**

    ---

    [Inference performance](../guide/performance.md): batching, KV cache residency,
    AMP, FA3 and offloading.

-   **Explain it**

    ---

    [Interpretability](../guide/interpretability.md): decision scores,
    permutation importance and grouped attribution.

-   **Search with it**

    ---

    [Black-box optimization](../guide/optimization.md): quantile-based expected
    improvement.

</div>

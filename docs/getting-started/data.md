# Data and preprocessing

Lattice accepts two shapes of input: NumPy arrays that are already numeric, and
pandas DataFrames whose column dtypes describe the table. The DataFrame path is the
richer one and is recommended whenever a table contains categorical or string
columns.

## NumPy arrays

An array passed to `fit` or `predict` must be castable to `float64`:

```python
clf.fit(X_train, y_train)      # X_train: (n_samples, n_features), numeric
```

If casting fails, Lattice raises a `TypeError` that names the offending dtype and
suggests passing a DataFrame instead. Sparse matrices are rejected explicitly;
convert with `X.toarray()` first.

Categorical positions inside an otherwise numeric array are declared by index,
before fitting:

```python
clf = LatticeClassifier()
clf.categorical_indices = [2, 7]
clf.fit(X_train, y_train)
```

Indices are zero-based, must be unique, and must lie inside the original column
range. After encoding, filtering and view permutation, Lattice remaps them so the
declared columns stay categorical in every ensemble member. The same argument is
accepted by the constructor (`LatticeClassifier(categorical_indices=[2, 7])`), which
is what `GridSearchCV` needs in order to clone the estimator.

## pandas DataFrames

For a DataFrame, dtypes decide the role of each column:

| dtype family | Treated as | Encoding |
| --- | --- | --- |
| `int*`, `float*`, `uint*` | numeric | imputed with the support mean |
| `category`, `object`, `string`, `bool` | categorical | ordinal encoding, `-1` for missing |
| anything else (e.g. `datetime64`) | dropped | reported when `verbose=True` |

Unseen categories are encoded as `-1`, the same code used for missing values, so a
new level in production data does not raise. Categorical columns with more than 40
observed levels trigger a warning: ordinal codes are a weak representation for
high-cardinality strings, and an external vectorizer (for example
Skrub's `TableVectorizer`) is often a better fit.

```python
clf = LatticeClassifier(verbose=True)
clf.fit(X_train, y_train)
# Columns classified as categorical: ['region']
# Columns classified as continuous: ['alcohol', 'malic_acid', ...]
```

Feature names are remembered in `feature_names_in_` when the input has named
columns, which makes the fitted estimator easier to audit.

## Missing values

Missingness is part of the model's input contract, not an error:

- numeric gaps are imputed from the support mean and flagged with an indicator,
- categorical gaps are encoded as `-1`,
- a query column that is entirely missing in one batch is still handled by the
  fitted encoder.

The one thing that changes shape is `predict(..., mask_nan_features=True)`. That
flag exists for SHAP-style attribution, where an all-NaN column means "this feature
is absent"; it is not inferred automatically, because natural missingness must not
silently change the feature set between batches.

## Targets

Classification labels are held as-is and encoded internally with a `LabelEncoder`;
`classes_` preserves the original labels and their order.

Regression targets are standardized with a `StandardScaler` before entering the
model, and predictions are transformed back to the original scale. `predict` returns
values in the units of `y`, and quantiles are likewise on the original scale.

## Checking incoming batches

Fitting a model does not guarantee that tomorrow's batch has the same columns.
[Input schema validation](../guide/schema.md) lets you freeze the expected dtypes,
missingness policy and observed domains, serialize them to JSON, and validate a new
DataFrame before it reaches the model.

## Practical checklist

- Prefer DataFrames when any column is categorical; dtypes then carry the intent.
- Keep `categorical_indices` consistent between `fit` and `predict`; a clone via
  `GridSearchCV` only preserves constructor arguments.
- Do not pass sparse matrices; densify first.
- Watch for high-cardinality categoricals and consider an external encoder.
- Keep the target in the original units; scaling is handled internally.
- Validate batch schemas in production with `InputSchema` rather than relying on
  silent `-1` encodings.

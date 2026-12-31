# scikit-learn integration

`LatticeClassifier` and `LatticeRegressor` are ordinary scikit-learn estimators:
`get_params` / `set_params`, `clone`, `score`, the standard tags, and pickle support
all behave as expected. That is deliberate — in-context models are easy to slot into
existing tooling, and the tooling is often the hard part.

## What works out of the box

```python
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("model", LatticeClassifier()),
])
scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
print(scores.mean(), scores.std())
```

Because the estimator declares `allow_nan=True`, pipelines do not have to impute
before the model — missing values are part of the accepted input.

!!! tip "Preprocessing is usually unnecessary"
    Lattice handles scaling, outliers and categorical encoding internally, so
    `StandardScaler` is redundant. Keep it only if the same pipeline also feeds another
    model, or if you want the transformer for downstream inspection.

## Model selection

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    LatticeClassifier(model_version="1.0"),
    {"n_estimators": [4, 8], "batch_size": [4, 8]},
    scoring="accuracy",
    cv=3,
    n_jobs=1,
)
search.fit(X_train, y_train)
print(search.best_params_, search.best_score_)
```

A few practical constraints:

- **Keep `n_jobs=1`.** Each worker process loads its own checkpoint copy, so parallel
  folds multiply memory by the number of workers. Parallelise across GPUs instead.
- **Budget for prediction, not fitting.** `fit` is cheap; every candidate is scored by
  running the full ensemble on the validation fold.
- **Pass structural arguments through the constructor.** `categorical_indices` set as
  an attribute after construction is lost when scikit-learn clones the estimator, so
  use `LatticeClassifier(categorical_indices=[2, 7])`.
- **Search small grids.** `n_estimators`, `model_size`, `batch_size` and
  `outlier_threshold` are the parameters worth spending fits on. Most others affect
  speed rather than accuracy.

## Tags and determinism

| Tag | Value | Consequence |
| --- | --- | --- |
| `non_deterministic` | `True` | repeated fits are not bit-identical |
| `allow_nan` | `True` | missing values are accepted without imputation |

`random_state` seeds view generation, so two runs on the same hardware agree to
floating-point precision. Cross-validation folds remain comparable, but do not expect
checksums to match across devices or `batch_size` values.

## Calibration and composition

`predict_proba` already averages an ensemble, which is why `average_logits=True` is the
default: averaged logits are typically better calibrated than averaged probabilities.
If you need an explicit calibration step, treat the estimator as any other classifier
— wrap it in `CalibratedClassifierCV` and expect the wrapper to refit the support set
per fold, which multiplies the prediction cost.

## Persistence inside pipelines

`joblib.dump` on a pipeline works because the estimator implements `__getstate__`:

```python
import joblib

joblib.dump(pipe, "artifacts/pipeline.joblib")
pipe = joblib.load("artifacts/pipeline.joblib")
```

The estimator drops its `nn.Module` and device from the pickle and reloads the
checkpoint on demand, so a pipeline artifact stays portable. See
[Saving and loading](persistence.md) for the size trade-offs.

## Known limits

- Sparse matrices are rejected; densify first.
- `partial_fit` does not exist. New data means a new `fit`.
- `n_jobs` on the estimator controls PyTorch threads, not task parallelism.
- `datetime` and `timedelta` columns are dropped by the encoder; expand them into
  numeric features before building the pipeline.

# Interpretability

Lattice offers three levels of explanation, from cheapest to most informative: the
decision scores of the classifier, permutation importance over single columns, and
grouped permutation importance over semantically related columns.

## Decision scores

`decision_function` returns the unbounded ensemble score behind `predict_proba`:

```python
scores = clf.decision_function(X_test)
```

- binary problems return `(n_samples,)`, positive values favouring `classes_[1]`,
- multi-class problems return `(n_samples, n_classes)` ordered like `classes_`,
- with `average_logits=True` these are pre-softmax logits, otherwise
  log-probabilities.

An unbounded scale is what attribution methods want: Shapley values and similar
decompositions assume an additive score, not a normalized probability. If you wrap
Lattice in a custom explainer, use `decision_function` as the model output.

## Permutation importance

scikit-learn's implementation works unchanged, because the estimator is a normal
classifier:

```python
import numpy as np
from sklearn.inspection import permutation_importance

result = permutation_importance(
    clf, X_test, y_test, scoring="accuracy", n_repeats=10, random_state=42
)

for index in np.argsort(-result.importances_mean, kind="stable"):
    print(f"{names[index]:<20} {100 * result.importances_mean[index]:6.2f} pp")
```

The number is the drop in held-out score when a column is shuffled, averaged over
repeats. It answers "how much does the model rely on this column to rank these rows
correctly", which is not the same question as "does this column cause the outcome".

!!! note "Cost"
    Each repeat re-runs the whole ensemble on a copy of the test set. Ten repeats on
    30 columns is 300 prediction passes. Enable `kv_cache=True` when the support set
    is fixed, and start with one or two repeats to check that the ranking is stable
    before paying for precision.

## Grouped permutation importance

Correlated columns split credit under single-column shuffling: shuffling either one
leaves the other intact, and both look unimportant. `grouped_permutation_importance`
shuffles a group of columns with the same row permutation, preserving the
relationships inside the group:

```python
from lattice.explain.inspection import grouped_permutation_importance

result = grouped_permutation_importance(
    clf,
    X_test,
    y_test,
    groups={"petal": [2, 3], "sepal": [0, 1]},
    scoring="accuracy",
    n_repeats=10,
    random_state=42,
)

print(f"baseline accuracy: {result.baseline_score:.1%}")
for name, drop in zip(result.group_names, result.importances_mean):
    print(f"{name}: {100 * drop:6.2f} pp")
```

Groups are a mapping from a name to DataFrame column labels or zero-based array
indices, and they may overlap. The returned `Bunch` contains:

| Field | Meaning |
| --- | --- |
| `group_names` | group names, in mapping order |
| `baseline_score` | score of the fitted estimator on the unshuffled data |
| `importances` | `(n_groups, n_repeats)` score drops |
| `importances_mean` | mean drop per group |
| `importances_std` | standard deviation per group |

```python
import pandas as pd

frame = pd.DataFrame(X_test, columns=names)
result = grouped_permutation_importance(
    clf, frame, y_test,
    groups={"demographics": ["age", "region"], "usage": ["sessions", "spend"]},
)
```

## SHAP-style absent-feature masking

A common explanation trick is to remove a feature by setting the whole column to
`NaN`. Lattice refuses to guess that intent, because real missingness must not change
the feature set behind your back. Opt in explicitly:

```python
scores = clf.decision_function(X_batch, mask_nan_features=True)
```

With the flag set, all-`NaN` query columns are treated as absent features. This is only
supported by the legacy ensemble generator without `asinh` or SVD branches, so pair it
with `preprocessing="legacy"` and an explicit `norm_methods` list.

## Choosing an approach

| Question | Tool |
| --- | --- |
| Which columns drive this prediction? | `decision_function` plus your own attribution method |
| Which columns drive held-out accuracy? | `sklearn.inspection.permutation_importance` |
| Which *blocks* of columns drive accuracy? | `grouped_permutation_importance` |
| What happens if a feature is unavailable? | `mask_nan_features=True` with a legacy ensemble |

## Caveats

- Permutation importance is measured against one scoring function; accuracy and ROC
  AUC can rank features differently.
- Shuffling breaks feature correlations, so single-column results understate the
  importance of redundant features. Prefer the grouped variant when you know the
  group structure.
- Attribution reflects the ensemble, not the checkpoint alone. Changing
  `n_estimators`, `norm_methods` or `preprocessing` can change the numbers.
- With in-context models, importance also depends on the support set. Report the
  support set alongside the ranking.

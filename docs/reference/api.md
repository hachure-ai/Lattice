# API reference

Everything importable from `lattice`:

| Object | Purpose |
| --- | --- |
| [`LatticeClassifier`](#lattice.LatticeClassifier) | in-context classification |
| [`LatticeRegressor`](#lattice.LatticeRegressor) | in-context regression and quantiles |
| [`InferenceConfig`](inference-config.md) | per-stage inference configuration |
| [`grouped_permutation_importance`](#lattice.inspection.grouped_permutation_importance) | grouped attribution |
| [`expected_improvement`](#lattice.optimization.expected_improvement) | acquisition scores for candidate selection |
| [`InputSchema`](#lattice.schema.InputSchema) | input contract inference and validation |

```python
import lattice

print(lattice.__all__)
# ['LatticeClassifier', 'LatticeRegressor', 'InferenceConfig']
```

Inherited methods (`save`, `load`, `set_inference_device`) are documented once on each
estimator; they share one implementation in the private base class.

::: lattice.LatticeClassifier
    options:
      heading_level: 2
      inherited_members: true
      members:
        - fit
        - predict
        - predict_proba
        - decision_function
        - save
        - load
        - set_inference_device

::: lattice.LatticeRegressor
    options:
      heading_level: 2
      inherited_members: true
      members:
        - fit
        - predict
        - save
        - load
        - set_inference_device

::: lattice.inspection.grouped_permutation_importance
    options:
      heading_level: 2

::: lattice.optimization.expected_improvement
    options:
      heading_level: 2

::: lattice.schema.InputSchema
    options:
      heading_level: 2
      members:
        - infer
        - validate
        - to_dict
        - from_dict

::: lattice.schema.ColumnSchema
    options:
      heading_level: 2

::: lattice.schema.SchemaIssue
    options:
      heading_level: 2

# API reference

Everything importable from `lattice`:

| Object | Purpose |
| --- | --- |
| [`LatticeClassifier`](#lattice.LatticeClassifier) | in-context classification |
| [`LatticeRegressor`](#lattice.LatticeRegressor) | in-context regression and quantiles |
| [`InferenceConfig`](inference-config.md) | per-stage inference configuration |
| [`grouped_permutation_importance`](#lattice.explain.inspection.grouped_permutation_importance) | grouped attribution |
| [`expected_improvement`](#lattice.evaluate.optimization.expected_improvement) | acquisition scores for candidate selection |
| [`InputSchema`](#lattice.data.schema.InputSchema) | input contract inference and validation |

```python
import lattice

print(lattice.__all__)
# ['LatticeClassifier', 'LatticeRegressor', 'InferenceConfig']
```

Inherited methods (`save`, `load`, `set_inference_device`) are documented once on each
estimator; they share one implementation in the private base class.

::: lattice.LatticeClassifier
    options:
      heading_level: 3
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
      heading_level: 3
      inherited_members: true
      members:
        - fit
        - predict
        - save
        - load
        - set_inference_device

::: lattice.explain.inspection.grouped_permutation_importance
    options:
      heading_level: 3

::: lattice.evaluate.optimization.expected_improvement
    options:
      heading_level: 3

::: lattice.data.schema.InputSchema
    options:
      heading_level: 3
      members:
        - infer
        - validate
        - to_dict
        - from_dict

::: lattice.data.schema.ColumnSchema
    options:
      heading_level: 3

::: lattice.data.schema.SchemaIssue
    options:
      heading_level: 3

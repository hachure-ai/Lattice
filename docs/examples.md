# Examples

The repository ships eight runnable scripts. Each one is short, self-contained and
runs on CPU with the default checkpoint, so they double as smoke tests.

```bash
git clone https://github.com/hachure-ai/Lattice.git
cd Lattice
pip install -e ".[test]"        # extra pulls in pandas for the DataFrame examples
python examples/01_quickstart.py
```

The first run downloads a checkpoint; later runs reuse the local cache.

| Script | What it demonstrates | Read more |
| --- | --- | --- |
| [`01_quickstart.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/01_quickstart.py) | classification and regression in one script, with `predict_proba` and point predictions | [Quickstart](getting-started/quickstart.md) |
| [`02_dataframe_categorical.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/02_dataframe_categorical.py) | pandas input with categorical dtypes, missing values and unseen levels in the query batch | [Data and preprocessing](getting-started/data.md) |
| [`03_kv_cache_batches.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/03_kv_cache_batches.py) | one fit, many prediction batches, support set encoded once | [Inference performance](guide/performance.md#kv-cache) |
| [`04_model_selection.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/04_model_selection.py) | `GridSearchCV` over the ensemble size | [scikit-learn integration](guide/sklearn.md#model-selection) |
| [`05_permutation_importance.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/05_permutation_importance.py) | feature ranking from the drop in held-out accuracy | [Interpretability](guide/interpretability.md#permutation-importance) |
| [`06_black_box_optimization.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/06_black_box_optimization.py) | a minimal optimization loop on a fixed candidate grid | [Black-box optimization](guide/optimization.md#a-complete-loop) |
| [`11_grouped_permutation_importance.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/11_grouped_permutation_importance.py) | joint importance of the petal and sepal feature groups | [Interpretability](guide/interpretability.md#grouped-permutation-importance) |
| [`42_input_schema.py`](https://github.com/hachure-ai/Lattice/blob/main/examples/42_input_schema.py) | inferring, serializing and enforcing an input contract | [Input schema validation](guide/schema.md) |

## Reading order

If you are new to the library, run them in numeric order — each script assumes only
what the previous one introduced. The two gaps in numbering (`07`–`10`, `12`–`41`)
are reserved for examples that ship with later releases.

## Reproducing a result

Every script fixes `random_state`, so two runs on the same machine agree. Pin the
checkpoint as well when you report numbers:

```python
from lattice import LatticeClassifier

clf = LatticeClassifier(model_size="default")
clf.fit(X_train, y_train)
print(clf.model_path_, clf.model_config_)
```

Exact last digits depend on device and batch shape; see
[Reproducibility](guide/classification.md#reproducibility).

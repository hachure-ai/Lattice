# Saving and loading

A fitted estimator is a self-contained artifact: encoders, ensemble views, class
labels and (optionally) the checkpoint weights. Shipping it is a first-class concern,
so `save` exposes what to include instead of deciding for you.

```python
clf.save("artifacts/churn.lattice")
restored = LatticeClassifier.load("artifacts/churn.lattice", device="cpu")
```

## What is saved

| Component | Default | Controlled by |
| --- | --- | --- |
| Encoders, ensemble generator, `classes_`, init parameters | always | – |
| Version metadata | always | – |
| Training data (support set) | included | `save_training_data` |
| KV cache | included when it exists | `save_kv_cache` |
| Model weights | excluded | `save_model_weights` |

Excluded unconditionally, because they are cheap to rebuild and hostile to
portability: the `nn.Module` itself, the resolved device, the resolved
`InferenceConfig`, and the absolute checkpoint path.

```python
clf.save(
    "artifacts/churn.lattice",
    save_model_weights=True,    # self-contained: no checkpoint download on load
    save_training_data=False,   # smaller file, needs the KV cache to predict
    save_kv_cache=True,
)
```

Excluding both the training data and the KV cache raises `ValueError`, because
prediction then has nothing to attend to. Fit with `kv_cache=True` if you want the
`save_training_data=False` route.

## File size

Sizes are dominated by three contributors, in order:

1. model weights, if `save_model_weights=True` (~150 MB for the default checkpoint,
   ~40 MB for tiny),
2. the KV cache, proportional to support rows × members × cache mode,
3. the support table itself, proportional to rows × columns.

For a production artifact that predicts many batches, `save_model_weights=True` plus
`save_kv_cache=True` buys the fastest cold start. For a research artifact that must
stay small, keep the cache off and let the loader fetch the checkpoint.

## Loading elsewhere

`load(path, device=...)` moves the estimator after unpickling:

```python
cuda_model = LatticeClassifier.load("artifacts/churn.lattice", device="cuda")
cpu_model = LatticeClassifier.load("artifacts/churn.lattice", device="cpu")
```

Because the device is not stored, the same file works on a laptop and on a GPU node.
A cache built under AMP is upcast to `float32` when it lands on CPU, with a one-time
warning.

## pickle and joblib

The same protocol is used by `pickle` and `joblib`, which means pipelines work without
special handling:

```python
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipe = Pipeline([("scale", StandardScaler()), ("model", LatticeClassifier())])
pipe.fit(X_train, y_train)
joblib.dump(pipe, "artifacts/pipe.joblib")
```

Version metadata is embedded in the artifact and checked at load time, so a file
written by an incompatible release fails loudly rather than producing quietly wrong
predictions.

## Privacy note

`save_training_data=False` removes the raw rows, which reduces exposure. It is not a
privacy guarantee: the KV cache still encodes the support context and is sufficient to
predict. Only ship artifacts to recipients you would trust with the support set.

## Checklist

- Pin the Lattice version in production; artifacts carry version metadata but not a
  compatibility shim.
- Decide between "small file" and "fast cold start" explicitly, and record the flags
  next to the artifact.
- Reload with an explicit `device` in serving code so behaviour does not depend on
  the presence of a GPU.
- Keep `model_path_` out of your deployment logic: it is intentionally not restored.

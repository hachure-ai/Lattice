# Black-box optimization

A regressor that predicts a distribution can decide what to evaluate next. Lattice
ships a small acquisition helper so that the example loop in the repository stays
short, while leaving the actual optimization loop to you.

```python
from lattice import LatticeRegressor
from lattice.evaluate.optimization import expected_improvement

reg = LatticeRegressor(kv_cache=True, n_estimators=2, device="cpu")
reg.fit(X_observed, y_observed)

scores = expected_improvement(reg, candidates, best_value=float(y_observed.min()))
next_index = int(scores.argmax())
```

## How the score is computed

`expected_improvement(regressor, X, *, best_value, direction="minimize", n_quantiles=64)`

1. The candidates are passed through `predict(output_type="quantiles")` on an evenly
   spaced grid of `n_quantiles` probability levels, `(i + 0.5) / n_quantiles`.
2. Improvement is formed per level: `max(best_value - q, 0)` for minimisation, or
   `max(q - best_value, 0)` for maximisation.
3. The improvements are averaged over the grid, giving one non-negative score per
   candidate, in input order. Higher is always better.

This is a discretized expected improvement: instead of integrating a closed-form
improvement function over a Gaussian, it averages over the model's own quantiles. It
therefore inherits whatever spread the regressor predicts, including asymmetry.

```python
scores = expected_improvement(reg, candidates, best_value=best_so_far, direction="maximize")
```

Arguments are validated: `best_value` must be finite, `n_quantiles` a positive
integer, and `direction` one of `"minimize"` or `"maximize"`.

## A complete loop

```python
import numpy as np

from lattice import LatticeRegressor
from lattice.evaluate.optimization import expected_improvement


def objective(X: np.ndarray) -> np.ndarray:
    return (X[:, 0] - 0.37) ** 2


X = np.array([[-0.9], [-0.55], [-0.15], [0.0], [0.2], [0.56], [0.85], [0.98]])
y = objective(X)
candidates = np.linspace(-0.93, 0.93, 64)[:, None]

reg = LatticeRegressor(
    model_size="tiny", n_estimators=2, device="cpu", n_jobs=2, kv_cache=True
)

for step in range(1, 4):
    reg.fit(X, y)                                     # new support set each round
    scores = expected_improvement(reg, candidates, best_value=float(y.min()))
    index = int(scores.argmax())
    next_X = candidates[index:index + 1]
    X = np.concatenate((X, next_X))
    y = np.concatenate((y, objective(next_X)))
    candidates = np.delete(candidates, index, axis=0)
    print(f"step {step}: x={next_X[0, 0]:.3f} best={y.min():.5f}")
```

Two properties make this loop cheap: `fit` is only an encoding step, and with
`kv_cache=True` the support set is not re-encoded between rounds that reuse the same
table. The repository's
[black-box optimization example](https://github.com/hachure-ai/Lattice/blob/main/examples/06_black_box_optimization.py)
is the same script with argument parsing.

## Batch selection

The function returns scores, not indices, so batching is a choice:

```python
order = np.argsort(-scores)
batch = candidates[order[:4]]
```

Picking several top candidates at once is cheaper per improvement but reduces
diversity: the scores are computed against the same `best_value`, so the top-k are
often neighbours in input space. If that matters, select greedily and refit after each
evaluation.

## Practical guidance

| Concern | Suggestion |
| --- | --- |
| Very few observations | the predictive spread is wide; scores are nearly flat — evaluate a space-filling batch first |
| Noisy objectives | keep `direction` and units consistent with `y`; consider refitting on the best-so-far instead of the last point |
| Expensive candidates | raise `n_quantiles` for a smoother integral, at proportionally higher decode cost |
| Many candidates | screen with `output_type="mean"`, then re-rank the top slice with `expected_improvement` |
| Reproducibility | fix `random_state` on the regressor; the acquisition itself is deterministic |

!!! warning "One regressor per round"
    `expected_improvement` uses the estimator as fitted. Refit before each round,
    otherwise the acquisition is computed for a support set that no longer matches the
    observed data.

The paper's full acquisition loop adds gradient ascent on the acquisition surface
before selecting a batch (Appendix C.6). The helper here covers the discrete,
candidate-grid case, which is what most engineering loops need.

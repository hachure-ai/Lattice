<section class="lattice-hero">
  <span class="lattice-hero__eyebrow">Tabular foundation models</span>
  <h1>Predict any table <em>in context</em>, without training.</h1>
  <p class="lattice-hero__lead">
    Lattice turns a labelled table into a predictor in a single <code>fit</code> call &mdash;
    no gradient steps, no hyperparameter search, no per-dataset training loop.
    It ships scikit-learn classifiers and regressors that accept NumPy arrays and
    pandas DataFrames with mixed numeric and categorical columns and missing values.
  </p>
  <div class="lattice-badges">
    <a href="https://arxiv.org/abs/2612.02229"><img src="https://img.shields.io/badge/arXiv-2612.02229-b31b1b?style=flat-square" alt="arXiv 2612.02229"></a>
    <img src="https://img.shields.io/badge/python-3.10%2B-1f5b52?style=flat-square" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/PyTorch-2.9%2B-1f5b52?style=flat-square" alt="PyTorch 2.9+">
    <img src="https://img.shields.io/badge/license-Apache--2.0-1f5b52?style=flat-square" alt="Apache-2.0">
    <a href="https://hachure-lattice.readthedocs.io/en/latest/?badge=latest"><img src="https://readthedocs.org/projects/hachure-lattice/badge/?version=latest" alt="Documentation status"></a>
  </div>
  <div class="lattice-hero__actions">
    <a class="lattice-btn" href="getting-started/quickstart/">Quickstart</a>
    <a class="lattice-btn lattice-btn--ghost" href="getting-started/installation/">Installation</a>
    <a class="lattice-btn lattice-btn--ghost" href="reference/api/">API reference</a>
    <a class="lattice-btn lattice-btn--ghost" href="https://arxiv.org/abs/2612.02229">Paper</a>
  </div>
</section>

## Why Lattice

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg .middle } **One call, no fine-tuning**

    ---

    `fit` only encodes the table and builds ensemble views. The pretrained
    checkpoint does the learning at prediction time, so a new dataset costs
    seconds, not GPU hours.

-   :material-table-large:{ .lg .middle } **Built for real tables**

    ---

    Mixed numeric and categorical columns, missing values, unseen categories and
    wide feature spaces are handled by dtype-aware preprocessing rather than
    manual feature engineering.

-   :material-chart-bell-curve-cumulative:{ .lg .middle } **Predictions with spread**

    ---

    The regressor exposes a full predictive distribution through quantiles, which
    is what makes uncertainty-aware selection and black-box optimization possible.

-   :material-puzzle:{ .lg .middle } **scikit-learn native**

    ---

    Estimators implement the usual `fit` / `predict` / `predict_proba` /
    `decision_function` contract, so `Pipeline`, `GridSearchCV` and
    `cross_val_score` work out of the box.

</div>

## Install and predict

=== "Release wheel"

    ```bash
    pip install https://github.com/hachure-ai/Lattice/releases/download/v1.0.0/lattice-1.0.0-py3-none-any.whl
    ```

=== "From source"

    ```bash
    git clone https://github.com/hachure-ai/Lattice.git
    cd Lattice
    pip install -e .
    # GPU inference on Linux also wants Triton:
    pip install -e ".[fast]"
    ```

=== "Verify"

    ```python
    import lattice

    print(lattice.__version__)          # 1.0.0
    print(lattice.__all__)              # LatticeClassifier, LatticeRegressor, InferenceConfig
    ```

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from lattice import LatticeClassifier

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)

clf = LatticeClassifier()        # downloads cls.ckpt from the Hugging Face Hub once
clf.fit(X_train, y_train)        # no gradients: encodes the support set only
proba = clf.predict_proba(X_test)
print(clf.score(X_test, y_test))
```

The first call downloads a checkpoint (about 150 MB) and caches it for later runs.
Pass `model_size="tiny"` for the 10M-parameter variant, or `model_path=".../cls.ckpt"`
to work offline. See [Checkpoints](getting-started/checkpoints.md) for the full matrix.

## How it works

<div class="lattice-diagram">
<svg viewBox="0 0 880 258" role="img" aria-label="Lattice prediction pipeline">
  <defs>
    <marker id="arw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="var(--lattice-muted)"></path>
    </marker>
  </defs>
  <g font-family="Inter, -apple-system, Segoe UI, sans-serif">
    <!-- stage 1 -->
    <rect x="8" y="56" width="152" height="104" rx="10" fill="none" stroke="var(--lattice-line)"></rect>
    <circle cx="26" cy="74" r="9" fill="var(--lattice-moss)"></circle>
    <text x="26" y="77.5" font-size="9.5" font-weight="700" fill="#f7f5ee" text-anchor="middle">1</text>
    <text x="24" y="102" font-size="10.5" font-weight="650" fill="var(--lattice-ink)">Support table</text>
    <text x="24" y="120" font-size="8.5" fill="var(--lattice-muted)">n rows &times; d columns</text>
    <text x="24" y="134" font-size="8.5" fill="var(--lattice-muted)">numeric + categorical</text>
    <text x="24" y="148" font-size="8.5" fill="var(--lattice-muted)">missing values allowed</text>

    <!-- stage 2 -->
    <rect x="188" y="56" width="152" height="104" rx="10" fill="none" stroke="var(--lattice-line)"></rect>
    <circle cx="206" cy="74" r="9" fill="var(--lattice-moss)"></circle>
    <text x="206" y="77.5" font-size="9.5" font-weight="700" fill="#f7f5ee" text-anchor="middle">2</text>
    <text x="204" y="102" font-size="10.5" font-weight="650" fill="var(--lattice-ink)">Encode</text>
    <text x="204" y="120" font-size="8.5" fill="var(--lattice-muted)">dtype-aware transform</text>
    <text x="204" y="134" font-size="8.5" fill="var(--lattice-muted)">impute + indicators</text>
    <text x="204" y="148" font-size="8.5" fill="var(--lattice-muted)">scale the target</text>

    <!-- stage 3 -->
    <rect x="368" y="56" width="152" height="104" rx="10" fill="none" stroke="var(--lattice-line)"></rect>
    <circle cx="386" cy="74" r="9" fill="var(--lattice-moss)"></circle>
    <text x="386" y="77.5" font-size="9.5" font-weight="700" fill="#f7f5ee" text-anchor="middle">3</text>
    <text x="384" y="102" font-size="10.5" font-weight="650" fill="var(--lattice-ink)">Ensemble views</text>
    <text x="384" y="120" font-size="8.5" fill="var(--lattice-muted)">m normalisation branches</text>
    <text x="384" y="134" font-size="8.5" fill="var(--lattice-muted)">&times; feature shuffles</text>
    <text x="384" y="148" font-size="8.5" fill="var(--lattice-muted)">&times; label shifts</text>

    <!-- stage 4 -->
    <rect x="548" y="56" width="152" height="104" rx="10" fill="none" stroke="var(--lattice-moss)"></rect>
    <circle cx="566" cy="74" r="9" fill="var(--lattice-moss)"></circle>
    <text x="566" y="77.5" font-size="9.5" font-weight="700" fill="#f7f5ee" text-anchor="middle">4</text>
    <text x="564" y="102" font-size="10.5" font-weight="650" fill="var(--lattice-ink)">In-context model</text>
    <text x="564" y="120" font-size="8.5" fill="var(--lattice-muted)">pretrained, frozen weights</text>
    <text x="564" y="134" font-size="8.5" fill="var(--lattice-muted)">column &rarr; row &rarr; ICL</text>
    <text x="564" y="148" font-size="8.5" fill="var(--lattice-muted)">optional KV cache</text>

    <!-- stage 5 -->
    <rect x="728" y="56" width="144" height="104" rx="10" fill="none" stroke="var(--lattice-line)"></rect>
    <circle cx="746" cy="74" r="9" fill="var(--lattice-moss)"></circle>
    <text x="746" y="77.5" font-size="9.5" font-weight="700" fill="#f7f5ee" text-anchor="middle">5</text>
    <text x="744" y="102" font-size="10.5" font-weight="650" fill="var(--lattice-ink)">Aggregate</text>
    <text x="744" y="120" font-size="8.5" fill="var(--lattice-muted)">average logits or</text>
    <text x="744" y="134" font-size="8.5" fill="var(--lattice-muted)">probabilities; quantiles</text>
    <text x="744" y="148" font-size="8.5" fill="var(--lattice-muted)">for regression</text>

    <!-- arrows -->
    <line x1="164" y1="108" x2="184" y2="108" stroke="var(--lattice-muted)" marker-end="url(#arw)"></line>
    <line x1="344" y1="108" x2="364" y2="108" stroke="var(--lattice-muted)" marker-end="url(#arw)"></line>
    <line x1="524" y1="108" x2="544" y2="108" stroke="var(--lattice-muted)" marker-end="url(#arw)"></line>
    <line x1="704" y1="108" x2="724" y2="108" stroke="var(--lattice-muted)" marker-end="url(#arw)"></line>

    <!-- bottom note -->
    <line x1="8" y1="196" x2="872" y2="196" stroke="var(--lattice-line)"></line>
    <text x="8" y="220" font-size="9" fill="var(--lattice-muted)">
      Steps 1&ndash;3 run once in fit(); steps 4&ndash;5 run per predict call.
    </text>
    <text x="8" y="238" font-size="9" fill="var(--lattice-muted)">
      Weights never change: the support set is consumed as context, not as training data.
    </text>
  </g>
</svg>
</div>

Because the model is never trained on your table, the usual split between
"training cost" and "inference cost" shifts. Preparing a dataset is cheap; the
per-call cost grows with the number of support rows, ensemble members and output
quantiles. The [inference performance](guide/performance.md) page covers the knobs
that control that cost.

## Results

<div class="lattice-stats">
  <div>
    <span class="lattice-stats__label">TabArena</span>
    <span class="lattice-stats__value">1,801</span>
    <span class="lattice-stats__note">Elo &middot; 51 datasets &middot; ~38M</span>
  </div>
  <div>
    <span class="lattice-stats__label">TALENT</span>
    <span class="lattice-stats__value">2,028.9</span>
    <span class="lattice-stats__note">Elo &middot; 262 datasets &middot; ~38M</span>
  </div>
  <div>
    <span class="lattice-stats__label">TabBench-Bio</span>
    <span class="lattice-stats__value">1,231</span>
    <span class="lattice-stats__note">Elo &middot; 44 targets &middot; ~38M</span>
  </div>
  <div>
    <span class="lattice-stats__label">Checkpoint</span>
    <span class="lattice-stats__value">38M</span>
    <span class="lattice-stats__note">10M for Lattice-tiny</span>
  </div>
</div>

| Benchmark | Evaluation set | Lattice (~38M) | Lattice-tiny (~10M) |
| --- | --- | ---: | ---: |
| [TabArena](https://tabarena.ai/) | 51 datasets | 1,801 | 1,681 |
| [TALENT](https://github.com/LAMDA-Tabular/TALENT) | 262 datasets | 2,028.9 | 1,919.0 |
| [TabBench-Bio](https://tabbench-bio.eu/) | 44 prediction targets | 1,231 | 1,217 |

Overall Elo from [Table 1 of the paper](https://arxiv.org/html/2612.02229v1#S4.T1).
Each benchmark uses its own rating scale, so numbers are not comparable across rows.

<figure class="lattice-figure" markdown>
![Lattice overview](lattice-overview.png)
<figcaption>
Overall Elo against inference time on TabArena and against checkpoint size on TALENT
(top), and six applications of the Predictive Harness (bottom).
</figcaption>
</figure>

The paper also introduces the **Predictive Harness**, which maps problems from
different domains onto the same context-query interface: robot action prediction,
game-playing reward models, EEG trial classification, SAT solver selection,
treatment-effect estimation and black-box search all become "fit a table, predict
a table".

## Explore

<div class="grid cards" markdown>

-   **Start with your data**

    ---

    [Installation](getting-started/installation.md), then
    [Quickstart](getting-started/quickstart.md), then
    [Data and preprocessing](getting-started/data.md).

-   **Tune inference**

    ---

    [Inference performance](guide/performance.md) covers devices, batching, KV
    caching and offloading; [Inference configuration](reference/inference-config.md)
    goes one level deeper.

-   **Understand predictions**

    ---

    [Interpretability](guide/interpretability.md) and
    [Regression](guide/regression.md#quantiles-and-prediction-intervals) explain
    attribution and uncertainty.

-   **Deploy and cite**

    ---

    [Saving and loading](guide/persistence.md) for artifacts, and
    [Citation](project/citation.md) for the BibTeX entry.

</div>

## Citation

```bibtex
@misc{liu2026latticetabularfoundationmodels,
  title         = {Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems},
  author        = {Si-Yang Liu and Hao-Run Cai and Yi-Chen Zhu and Wei-Xiang Mao
                   and Guo Yu and Zhen Xu and Heng-Zhuang Li and Guannan Lai
                   and Di-Fei Song and Yu-Sheng Li and Zi-Rong Li and Hong-Lin Ren
                   and Jin-Hao Sheng and Shao-De Dong and Zhanli Li and An-Yang Ji
                   and De-Chuan Zhan and Lan-Zhe Guo and Jun-Peng Jiang and Han-Jia Ye},
  year          = {2026},
  eprint        = {2612.02229},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.02229}
}
```

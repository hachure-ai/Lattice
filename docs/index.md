---
hide:
  - navigation
  - toc
---

<div class="lattice-home" markdown="1">

<section class="lattice-hero" markdown="1">

<h1 id="tabular-prediction-in-context">Tabular prediction<br><em>in context</em></h1>

Lattice uses labeled rows to classify new examples or predict numeric values. Work with NumPy or pandas through a scikit-learn API, without fine-tuning.

[Get started :material-arrow-right:](#install-and-predict){ .hero-primary }
[:material-play-circle-outline: Try live demo](https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction){ .hero-secondary }

</section>

<nav class="shortcuts" aria-label="Resources" markdown="1">

[:material-code-braces: API reference](reference/api.md)
[:material-cube-outline: Checkpoints](getting-started/checkpoints.md)
[:material-chart-box-outline: Benchmarks](benchmarks.md)
[:material-file-document-outline: Research paper :material-arrow-top-right:](https://arxiv.org/abs/2612.02229)

</nav>

<div class="start" markdown="1">
<div class="install" markdown="1">

## Install and predict

Install Lattice with Python 3.10+ and PyTorch 2.9+. Version 1.1.0 includes the 1.1 classifier and regressor (Small 8 or Tiny 4 by default). [Compare versions](getting-started/checkpoints.md).

=== "PyPI"

    ```bash
    pip install --upgrade "hachure-lattice>=1.1.0"
    ```

=== "Source"

    ```bash
    git clone https://github.com/hachure-ai/Lattice.git
    cd Lattice
    pip install -e .
    ```

=== "Verify"

    ```python
    from importlib.metadata import version

    print(version("hachure-lattice"))
    ```

The first `fit` downloads the default checkpoint (about 150 MB). For a smaller download, pass `model_size="tiny"`.

[Installation guide :material-arrow-right:](getting-started/installation.md){ .more }

</div>
<div class="example" markdown="1">

=== "Classification"

    ```python
    from sklearn.datasets import load_wine
    from sklearn.model_selection import train_test_split
    from lattice import LatticeClassifier

    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, random_state=0
    )

    model = LatticeClassifier()
    model.fit(X_train, y_train)
    print(model.predict_proba(X_test[:3]))
    ```

    [Predict labels and probabilities :material-arrow-right:](getting-started/quickstart.md#classification){ .more }

=== "Regression"

    ```python
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from lattice import LatticeRegressor

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=0
    )

    model = LatticeRegressor()
    model.fit(X_train, y_train)
    print(model.predict(X_test[:3]))
    ```

    [Estimate prediction intervals :material-arrow-right:](getting-started/quickstart.md#regression){ .more }

</div>
</div>

<section class="features" aria-labelledby="why-lattice" markdown="1">

## Why Lattice

<div class="feature-controls" hidden>
  <button type="button" aria-label="Previous feature">←</button>
  <button type="button" aria-label="Pause rotation">Pause</button>
  <button type="button" aria-label="Next feature">→</button>
</div>

<div class="grid cards" markdown>

-   :material-table-large: **Mixed data**

    Use numeric and categorical features together, including missing values and unseen categories.

    [Prepare a table](getting-started/data.md)

-   :material-chart-bell-curve: **Uncertainty**

    Use class probabilities or pick two quantiles to form a regression interval.

    [Explore quantiles](guide/regression.md#quantiles-and-prediction-intervals)

-   :material-lightning-bolt-outline: **Repeated predictions**

    Cache the labeled context once when you need to score many batches against the same table.

    [Tune inference](guide/performance.md)

-   :material-lan: **Existing pipelines**

    Use the estimators with scikit-learn pipelines, cross-validation and grid search.

    [Integrate with scikit-learn](guide/sklearn.md)

-   :material-chart-bar: **Feature importance**

    Measure how prediction quality changes when you shuffle one feature or a group of columns.

    [Explain predictions](guide/interpretability.md)

-   :material-content-save-outline: **Model persistence**

    Save a fitted estimator and reload it with its encoders, class labels and optional weights.

    [Save a model](guide/persistence.md)

</div>

</section>

## How it works

Lattice reads examples from your table while its pretrained weights stay fixed. A call to `fit` prepares the labeled context. Each `predict` call supplies new rows.

<ol class="pipeline">
  <li><strong>Context</strong><span>Pair feature rows with known targets.</span></li>
  <li><strong>Encoding</strong><span>Transform columns according to their data types.</span></li>
  <li><strong>Ensemble</strong><span>Build views with different transforms and column orders.</span></li>
  <li><strong>Inference</strong><span>Read the context and query rows together.</span></li>
  <li><strong>Prediction</strong><span>Combine class scores or regression quantiles.</span></li>
</ol>

The number of context rows, ensemble members and requested quantiles affects prediction time.
See [inference performance](guide/performance.md) for batching and caching options.

## Results

The table shows overall Elo from [Table 1 of the paper](https://arxiv.org/html/2612.02229v1#S4.T1).
Compare the models within a row. Each benchmark has its own rating scale.

| Benchmark | Evaluation set | Lattice (~38M) | Lattice-tiny (~10M) |
| --- | --- | ---: | ---: |
| [TabArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=tabarena) | 51 datasets | 1,801 | 1,681 |
| [TALENT](https://github.com/LAMDA-Tabular/TALENT) | 262 datasets | 2,028.9 | 1,919.0 |
| [TabBench-Bio](https://tabbench-bio.eu/) | 44 prediction targets | 1,231 | 1,217 |

[See benchmark details and the original figure :material-arrow-right:](benchmarks.md){ .more }

## Explore

- **Work with several targets.** [Lattice-MT](https://github.com/hachure-ai/Lattice-MT) predicts classification and regression targets together from one table.
- **Understand predictions.** Start with [feature attribution](guide/interpretability.md) or explore [all capabilities](guide/capabilities.md).
- **Deploy a predictor.** Choose a [checkpoint](getting-started/checkpoints.md), configure [inference](reference/inference-config.md) and [save your fitted model](guide/persistence.md).
- **Apply Lattice to other domains.** The [Predictive Harness](https://arxiv.org/abs/2612.02229) maps tasks such as robot action prediction and black-box search to context and query rows. See the [examples](examples.md).

## Citation

If you use Lattice in your research, cite [Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems](https://arxiv.org/abs/2612.02229).

[Copy the BibTeX entry and record your version :material-arrow-right:](project/citation.md){ .more }

</div>

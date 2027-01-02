> **TabBioMed benchmark branch** based on Lattice 1.1.2. See [TabBioMed setup](TABBIOMED.md) for installation, evaluation settings and memory requirements.

<p align="center">
  <a href="https://hachure-lattice.readthedocs.io/en/latest/">
    <img src="https://raw.githubusercontent.com/hachure-ai/Lattice/main/docs/assets/lattice-banner.svg" width="100%" alt="Lattice — Tabular foundation models">
  </a>
</p>

<p align="center">
  <strong>From Tabular Foundation Models to General-Purpose Predictive Systems</strong><br>
  Nanjing University &amp; Lattice Team
</p>

<p align="center">
  <strong>English</strong> · <a href="https://github.com/hachure-ai/Lattice/blob/main/README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/hachure-ai/Lattice/blob/main/examples/quickstart.ipynb"><img src="https://img.shields.io/badge/Try_in_Colab-374151?logo=googlecolab&amp;logoColor=F9AB00" alt="Try in Colab"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction"><strong>Live demo</strong></a> &nbsp; · &nbsp;
  <a href="https://hachure-lattice.readthedocs.io/en/latest/"><strong>Documentation</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="#checkpoints">Checkpoints</a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2612.02229">Paper</a> &nbsp; · &nbsp;
  <a href="#citation">Cite</a>
</p>

**Lattice** uses labeled rows in your table to predict a class or a numeric value for new rows.
It works with NumPy arrays and pandas DataFrames, including mixed column types and missing
values. The pretrained weights stay fixed during prediction.

| Your task | Start with | Output |
| --- | --- | --- |
| Classify rows | [`LatticeClassifier`](https://hachure-lattice.readthedocs.io/en/latest/guide/classification/) | Labels, probabilities and decision scores |
| Predict a number | [`LatticeRegressor`](https://hachure-lattice.readthedocs.io/en/latest/guide/regression/) | Means, quantiles and prediction intervals |
| Predict several targets together | [Lattice-MT](https://github.com/hachure-ai/Lattice-MT) | Multiple classification and regression targets on the same table |

> **Lattice 1.1** is the default for classification and regression in hachure-lattice 1.1.0. Small uses 8 members.
> Tiny uses 4 by default and accepts `n_estimators=8`. Both sizes support quantiles and prediction intervals.
> [Choose a checkpoint](#checkpoints-for-lattice-10-and-11).

## Quick start

In the [interactive notebook](https://github.com/hachure-ai/Lattice/blob/main/examples/quickstart.ipynb), classify wines by cultivar,
then hide a measurement and check how often its prediction interval contains the true value.

Install [`hachure-lattice`](https://pypi.org/project/hachure-lattice/) with Python 3.10+ and PyTorch 2.9+.
You can run these examples on CPU or CUDA, or [try a dataset in the browser](https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction).

### Installation

```bash
pip install --upgrade "hachure-lattice>=1.1.0"
```

<details>
<summary>Install from source and enable CUDA acceleration</summary>

```bash
git clone https://github.com/hachure-ai/Lattice.git
cd Lattice
pip install -e .
```

On Linux, install a CUDA build of PyTorch and run `pip install -e ".[fast]"` to include
Triton. The CUDA benchmarks used PyTorch 2.14.1+cu130 and Triton 3.8.0.

</details>

### Classification and regression

Use the scikit-learn interface to classify wines from their chemical measurements.

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from lattice import LatticeClassifier

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

clf = LatticeClassifier()
clf.fit(X_train, y_train)
print(clf.predict(X_test[:3]))
print(clf.predict_proba(X_test[:3]))
```

<details>
<summary>Regression example with prediction intervals</summary>

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from lattice import LatticeRegressor

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

reg = LatticeRegressor()
reg.fit(X_train, y_train)
print(reg.predict(X_test[:3]))
print(reg.predict(X_test[:3], output_type="quantiles", alphas=[0.1, 0.9]))
```

</details>

The first `fit` downloads a [checkpoint](#checkpoints) from Hugging Face and caches it locally.
Pass `model_size="tiny"` for the smaller model. For weights downloaded from
[ModelScope](https://modelscope.cn/models/hachure-ai/Lattice), pass the local file via `model_path`.
For NumPy input, set `clf.categorical_indices` to the zero-based positions
of categorical columns before calling `fit`.

[More examples](https://hachure-lattice.readthedocs.io/en/latest/examples/) ·
[Data and preprocessing](https://hachure-lattice.readthedocs.io/en/latest/getting-started/data/) ·
[API reference](https://hachure-lattice.readthedocs.io/en/latest/reference/api/)

### Checkpoints for Lattice 1.0 and 1.1

With no local path, both estimators download 1.1. Set `model_version="1.0"`
to use the previous checkpoints. The 1.1 weights are available for [Small](https://huggingface.co/hachure-ai/Lattice/tree/main/v1.1)
or [Tiny](https://huggingface.co/hachure-ai/Lattice-tiny/tree/main/v1.1) on Hugging Face, and in the
[v1.1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-small)
or [v1.1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-tiny) folders on ModelScope.

```python
from lattice import LatticeClassifier, LatticeRegressor

tiny = LatticeClassifier(model_size="tiny")                  # 4 members
tiny8 = LatticeClassifier(model_size="tiny", n_estimators=8)
clf = LatticeClassifier(kv_cache=True)                       # Small, 8 members
proba = clf.fit(X_train, y_class).predict_proba(X_test)

reg = LatticeRegressor(model_size="tiny", kv_cache=True).fit(X_train, y_numeric)
out = reg.predict(X_test, output_type=["mean", "quantiles"], alphas=[0.05, 0.95])
low, high = out["quantiles"].T
```

For a local file, use e.g. `LatticeClassifier(model_path="default/cls.ckpt")`.
The default `model_version="auto"` detects the version from the contents at
fit time. An explicit version must match the file. Check `model_version_`
after fitting to see which version was loaded.

The default `random_state="auto"` uses 42 for 1.0 and 0 for 1.1. Pass an
integer to override it. The 1.1 loader accepts a raw PyTorch state dict
or a mapping containing `state_dict` and an optional `config`. New files
can declare `lattice_version="1.1"` at the top level or inside `config`.
If present, `model_size` (`"small"` or `"tiny"`) and `task` (`"classification"`
or `"regression"`) must agree with the weights. The fitted 1.1 estimator
reports the detected size in `model_size_` and the checkpoint configuration
in `model_config_` (empty for raw weights). Fine-tuning, TabEBM and individual member predictions require 1.0.

After fitting, `n_estimators_` reports the selected count. Tiny uses the first
four members of the eight-member recipe by default. Both counts split evenly between standardization and
a signed cube root followed by standardization. For more than ten classes
the classifier uses mixed-radix label embeddings and hierarchical prediction.
This requires `kv_cache=False` and additional ICL passes per member.
Both versions return means, medians, variance, requested quantiles and the
full 999-point grid. The 5th and 95th percentiles above form a nominal 90%
prediction interval. Check coverage on held-out rows before relying on it.
The new 1.1 regressor follows the 1.0 aggregation rule. With eight members it
drops the lowest and highest prediction at each quantile, so means can differ
from earlier 1.1 builds. Four members use an untrimmed average.

The 1.1 estimators use
automatic batching and do not expose row embeddings. With the default
`kv_cache=False`, prediction processes training and query rows together.
Set `kv_cache=True` for repeated queries against a fitted context.
For a saved CPU context, `set_inference_device("cuda")` moves the model
and leaves the training context on the CPU until the first prediction.
Later queries reuse the resident context. Numerical results can differ
slightly between execution modes. For arrays
with integer category codes, pass zero-based `categorical_indices`.

## Results

The [paper](https://arxiv.org/abs/2612.02229) evaluates Lattice on TabArena, TALENT,
TabBench-Bio and BeyondArena. The table reports overall Elo for Lattice 1.0 from
[Table 1](https://arxiv.org/html/2612.02229v1#S4.T1). Compare the two models within each
row because each benchmark has its own rating scale.

| Benchmark | Evaluation set | Lattice (~38M) | Lattice-tiny (~10M) |
| --- | --- | ---: | ---: |
| [TabArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=tabarena) | 51 datasets | 1,801 | 1,681 |
| [TALENT](https://github.com/LAMDA-Tabular/TALENT) | 262 datasets | 2,028.9 | 1,919.0 |
| [TabBench-Bio](https://tabbench-bio.eu/) | 44 prediction targets | 1,231 | 1,217 |

[![Lattice overview with TabArena and TALENT performance plots and six predictive applications](https://raw.githubusercontent.com/hachure-ai/Lattice/main/docs/lattice-overview.png)](https://raw.githubusercontent.com/hachure-ai/Lattice/main/docs/lattice-overview.png)

*Figure 1 compares overall Elo with inference time on TabArena and with
checkpoint size on TALENT (top), and shows six applications of the Predictive
Harness (bottom).*

The **Predictive Harness** uses a common interface for these applications. Each task supplies
labeled context rows and query rows for the model to predict.
[Read the benchmark guide](https://hachure-lattice.readthedocs.io/en/latest/benchmarks/).

## Checkpoints

The table lists **1.1** and **1.0** checkpoints. The ModelScope folders contain the same files as the corresponding Hugging Face versions.

| Model | Parameters | `model_size` | Classification | Regression | ModelScope |
| --- | ---: | --- | --- | --- | --- |
| [Lattice 1.1](https://huggingface.co/hachure-ai/Lattice/tree/main/v1.1) | ~38M | `"default"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/main/v1.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/main/v1.1/reg.ckpt) | [v1.1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-small) |
| [Lattice-tiny 1.1](https://huggingface.co/hachure-ai/Lattice-tiny/tree/main/v1.1) | ~10M | `"tiny"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/main/v1.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/main/v1.1/reg.ckpt) | [v1.1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-tiny) |
| [Lattice 1.0](https://huggingface.co/hachure-ai/Lattice/tree/v1.0.1) | ~38M | `"default"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/v1.0.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/v1.0.1/reg.ckpt) | [v1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-small) |
| [Lattice-tiny 1.0](https://huggingface.co/hachure-ai/Lattice-tiny/tree/v1.0.1) | ~10M | `"tiny"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/v1.0.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/v1.0.1/reg.ckpt) | [v1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-tiny) |

Download `cls.ckpt` for classification or `reg.ckpt` for regression. For example, if you saved
the 1.1 classifier in `v1.1-small/`, use `LatticeClassifier(model_path="v1.1-small/cls.ckpt")`;
the 1.0 classifier in `v1-small/` uses `LatticeClassifier(model_path="v1-small/cls.ckpt")`.
Each checkpoint includes its architecture details.

## Capabilities

The [capabilities guide](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/)
lists the optional modules and their entry points.

| Area | What you can do |
| --- | --- |
| [Prediction and uncertainty](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#prediction-and-uncertainty) | Conformal intervals, prediction sets, predictive distributions, ordinal / multilabel / multi-target / survival / count models |
| [Decisions](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#decisions) | Probability calibration, abstention, decision thresholds, cost-sensitive labels |
| [Explain](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#explain) | Permutation Shapley, partial dependence, ALE, interactions, counterfactuals, context influence |
| [Context](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#context) | Fixed-size and class-balanced selection, nearest-neighbor retrieval, coresets, weighted context, rolling updates, imputation |
| [Data](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#data) | Schema validation, streamed CSV/Parquet prediction, text and datetime encoders, drift reports |
| [Adapt](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#adapt) | Self-training, episodic fine-tuning, distillation, [sampling prior correction](https://hachure-lattice.readthedocs.io/en/latest/guide/classification/#imbalanced-classes), label-shift correction, monotone constraints |
| [Evaluate](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#evaluate) | Quantile and interval metrics, slice reports, paired bootstrap, backtests, feature selection, ranking, optimization, active learning |
| [Ensemble](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#ensemble) | Fitted ensembles, member inspection, learned weights |

## Inference options

The options below describe 1.0. Lattice 1.1 selects batches automatically and uses fixed preprocessing.

| Option | Effect |
| --- | --- |
| `device="cpu"` | Force CPU inference. |
| `n_estimators` | Choose the number of ensemble members. |
| `batch_size=8` | Set a fixed batch size, or use `"auto"` to retry with smaller batches when memory runs low. |
| `kv_cache=True` | Reuse the encoded context when predicting multiple batches. |
| `clf.decision_function(X)` | Get pre-softmax class scores for attribution, including a signed 1-D score for binary classification. |

<details>
<summary>Batch size and KV cache placement</summary>

A fixed batch size keeps the cache on the device. With `batch_size="auto"`, the estimator
follows `kv_cache_device`. Its default, `"auto"`, moves the cache to the GPU when it fits
in a quarter of reclaimable memory. Otherwise it uses pinned host memory. For small test
sets a resident cache is roughly twice as fast for cached prediction.
See [Inference performance](https://hachure-lattice.readthedocs.io/en/latest/guide/performance/).

</details>

<details>
<summary>CUDA acceleration and environment variables</summary>

On first use, the CUDA inference fast path compares Triton residual scores and
scales against native PyTorch on the inference GPU. CUDA builds exposing
`aten::_fused_rms_norm` also qualify for accelerated block input LayerNorm,
head-wise Q/K RMSNorm and SwiGLU. The encoder checks representative LayerNorm
and SwiGLU outputs on these builds and falls back to PyTorch if its checks fail.
Q/K fusion has a separate numerical check when requested. Results are cached
in the process, with encoder checks specific to the GPU and model width. On
the RTX PRO 6000 Blackwell, PyTorch 2.9.0 with Triton 3.5.0 uses the native
encoder after these checks.
On the vectorized path, KV-cached models also pack the SwiGLU gate and up
weights for one projection and reuse a row-major buffer for interleaved blocks.
Flash Attention 3 needs a Hopper GPU (sm90), CUDA >= 12.3 and a
`flash_attn_interface` built from the `hopper/` sources of FlashAttention.

The following environment variables control CUDA inference.

| Variable | Default | Effect |
| --- | --- | --- |
| `LATTICE_FASTPATH` | `auto` | `0`/`off` disables the model fast path. `auto` selects kernels for supported CUDA inference models after the numerical checks. |
| `LATTICE_FASTPATH_KV` | `1` | `0`/`off` keeps a KV-cached fit on the eager encoder. Supported cached interleaved models also use fused Q/K and rotary embeddings under AMP. |
| `LATTICE_FUSED` | `0` | `1` requests additional fusions on the uncached AMP path after a device self-test, including opt-in SwiGLU on the legacy path. The vectorized block input, Q/K and SwiGLU kernels use `LATTICE_FASTPATH`. |
| `LATTICE_TEST_CHUNK_CELLS` | `2000000` | Cell budget (`rows x features`) of one cached test forward, the main prediction-time memory knob. |

</details>

## Citation

If you use Lattice in your research, please cite the paper.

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

## License and acknowledgements

The code in this repository is licensed under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for attribution, including TabICLv2 and NVIDIA
structured-data-models. The published checkpoints are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

We thank the authors and maintainers of TabArena, TALENT, BeyondArena, and
TabBench-Bio for making their benchmarks available to the research community.

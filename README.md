<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/lattice-lockup-dark.svg">
    <img src="docs/lattice-lockup.svg" alt="Lattice" width="360">
  </picture>
</p>

<p align="center">
  <strong>From Tabular Foundation Models to General-Purpose Predictive Systems</strong><br>
  Nanjing University &amp; Lattice Team
</p>

<p align="center">
  <a href="https://hachure-lattice.readthedocs.io/en/latest/?badge=latest"><img src="https://readthedocs.org/projects/hachure-lattice/badge/?version=latest" alt="Documentation status"></a>
  <a href="https://arxiv.org/abs/2612.02229"><img src="https://img.shields.io/badge/arXiv-2612.02229-b31b1b" alt="arXiv 2612.02229"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-1f5b52" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.9%2B-1f5b52" alt="PyTorch 2.9+">
  <img src="https://img.shields.io/badge/license-Apache--2.0-1f5b52" alt="Apache-2.0">
</p>

<p align="center">
  <a href="https://hachure-lattice.readthedocs.io/"><strong>Docs</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://arxiv.org/abs/2612.02229"><strong>Paper</strong></a> &nbsp;&middot;&nbsp;
  <a href="https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction"><strong>Live demo</strong></a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;&middot;&nbsp;
  <a href="#results">Results</a> &nbsp;&middot;&nbsp;
  <a href="#checkpoints">Checkpoints</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/hachure-ai/Lattice-MT">Lattice-MT</a>
</p>

Lattice is a family of tabular foundation models for in-context prediction
without fine-tuning. This repository provides scikit-learn-style classifiers
and regressors for single-target prediction with NumPy arrays and pandas
DataFrames, including mixed numeric and categorical features and missing values.

Use [Lattice-MT](https://github.com/hachure-ai/Lattice-MT) to predict multiple
targets jointly from the same feature table, including classification and
regression targets in a single call.

The paper evaluates Lattice on TabArena, TALENT, BeyondArena, and TabBench-Bio.
It also introduces the **Predictive Harness**, which maps problems across
domains to a common context-query prediction interface.

**At a glance**

- In-context prediction without fine-tuning.
- scikit-learn-style `fit`, `predict` and `predict_proba` on NumPy arrays and
  pandas DataFrames.
- Mixed numeric and categorical features, with missing values handled natively.
- Two checkpoints: Lattice (~38M) and Lattice-tiny (~10M).
- CPU and CUDA inference, with an optional KV cache for repeated prediction.

## Results

[![Lattice overview with TabArena and TALENT performance plots and six predictive applications](docs/lattice-overview.png)](docs/lattice-overview.png)

*Figure 1 compares overall Elo with inference time on TabArena and with
checkpoint size on TALENT (top), and shows six applications of the Predictive
Harness (bottom).*

| Benchmark | Evaluation set | Lattice (~38M) | Lattice-tiny (~10M) |
| --- | --- | ---: | ---: |
| [TabArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=tabarena) | 51 datasets | 1,801 | 1,681 |
| [TALENT](https://github.com/LAMDA-Tabular/TALENT) | 262 datasets | 2,028.9 | 1,919.0 |
| [TabBench-Bio](https://tabbench-bio.eu/) | 44 prediction targets | 1,231 | 1,217 |

Overall Elo from [Table 1 of the paper](https://arxiv.org/html/2612.02229v1#S4.T1).
Each benchmark uses its own rating scale.

## Capabilities

Beyond the core estimator, Lattice ships opt-in helpers grouped by the question
they answer. Every module stays importable from its package, and none of them
changes the core prediction path.

| Area | What you can do |
| --- | --- |
| Prediction and uncertainty | Conformal intervals, prediction sets, predictive distributions, ordinal / multilabel / multi-target / survival / count models |
| Decisions | Probability calibration, abstention, decision thresholds, cost-sensitive labels |
| Explain | Permutation Shapley, partial dependence, ALE, interactions, counterfactuals, context influence |
| Context | Fixed-size selection, nearest-neighbor retrieval, coresets, weighted context, rolling updates, imputation |
| Data | Schema validation, streamed CSV/Parquet prediction, text and datetime encoders, drift reports |
| Adapt | Self-training, episodic fine-tuning, distillation, label-shift correction, monotone constraints |
| Evaluate | Quantile and interval metrics, slice reports, paired bootstrap, backtests, feature selection, ranking, optimization, active learning |
| Ensemble | Fitted ensembles, member inspection, learned weights |

The [Capabilities page](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/)
lists every module with its entry points.

## Quick start

Try Lattice in your browser with the [Hugging Face demo](https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction).
Upload a CSV to run classification or regression.

### Installation

Install the distribution from PyPI. It is named `hachure-lattice`, while the import
package stays `lattice`:

```bash
pip install hachure-lattice
```

For a source checkout:

```bash
git clone https://github.com/hachure-ai/Lattice.git
cd Lattice
pip install -e .
```

Lattice requires Python >= 3.10 and PyTorch >= 2.9.0. Both CPU and CUDA
inference are supported. For GPU inference on Linux, install a CUDA build of
PyTorch and run `pip install -e ".[fast]"` to include Triton. The CUDA
benchmarks used PyTorch 2.14.1+cu130 and Triton 3.8.0.

### Classification and regression

```python
from lattice import LatticeClassifier, LatticeRegressor

clf = LatticeClassifier()        # downloads cls.ckpt from Hugging Face Hub
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)

reg = LatticeRegressor()         # downloads reg.ckpt from Hugging Face Hub
reg.fit(X_train, y_train)
pred = reg.predict(X_test)
```

The checkpoints are downloaded once and cached by `huggingface_hub` at
revision `v1.0.1`. Pass `model_size="tiny"` to use the smaller
`hachure-ai/Lattice-tiny` checkpoints, or `model_path=".../cls.ckpt"` to load a
local file and avoid network access.

Declare categorical columns before fitting if `X` is a NumPy array:

```python
clf.categorical_indices = [2, 7]
```

## Checkpoints

The links below point to the `v1.0.1` revision used by the estimators.

| Model | Parameters | `model_size` | Classification | Regression |
| --- | ---: | --- | --- | --- |
| [Lattice](https://huggingface.co/hachure-ai/Lattice) | ~38M | `"default"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/v1.0.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/v1.0.1/reg.ckpt) |
| [Lattice-tiny](https://huggingface.co/hachure-ai/Lattice-tiny) | ~10M | `"tiny"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/v1.0.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/v1.0.1/reg.ckpt) |

Architecture details are stored in each checkpoint.

## Inference options

- `device="cpu"` forces CPU inference.
- `n_estimators=...` changes the number of ensemble members.
- `batch_size=...` trades speed for memory. It defaults to `8`; `"auto"` picks a
  batch per call and retries smaller ones on OOM. It also decides where a KV
  cache lives: a fixed integer keeps it on the device, while `"auto"` follows
  `kv_cache_device` (`"auto"` by default), which promotes the cache to the GPU
  when it fits a quarter of the reclaimable memory and keeps it in pinned host
  memory otherwise. A resident cache is roughly twice as fast for cached
  prediction on small test sets; the host fallback is the safety net for tables
  whose cache does not fit.
- `clf.decision_function(X)` returns pre-softmax class scores (a signed 1-D
  score in the binary case) for attribution methods such as Shapley values.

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

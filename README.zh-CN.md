<p align="center">
  <a href="https://hachure-lattice.readthedocs.io/en/latest/">
    <img src="docs/assets/lattice-banner.svg" width="100%" alt="Lattice — 表格基础模型">
  </a>
</p>

<p align="center">
  <strong>从表格基础模型到通用预测系统</strong><br>
  南京大学与 Lattice 团队
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/hachure-ai/Lattice/blob/main/examples/quickstart.ipynb"><img src="https://img.shields.io/badge/Try_in_Colab-374151?logo=googlecolab&amp;logoColor=F9AB00" alt="在 Colab 中运行"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction"><strong>在线体验</strong></a> &nbsp; · &nbsp;
  <a href="https://hachure-lattice.readthedocs.io/en/latest/"><strong>使用文档</strong></a> &nbsp; · &nbsp;
  <a href="#快速上手">快速上手</a> &nbsp; · &nbsp;
  <a href="#评测结果">评测结果</a> &nbsp; · &nbsp;
  <a href="#模型权重">模型权重</a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2612.02229">论文</a> &nbsp; · &nbsp;
  <a href="#引用">引用</a>
</p>

**Lattice** 是一系列表格基础模型。给定表格中已有标签的样本，Lattice 就能预测新样本的类别或数值。
它支持 NumPy 数组和 pandas DataFrame，可以处理同时包含数值列、类别列和缺失值的表格。
调用 `fit` 时，模型将带标签的样本作为上下文，预训练权重保持不变，无需微调。

| 任务 | 推荐接口 | 输出 |
| --- | --- | --- |
| 分类 | [`LatticeClassifier`](https://hachure-lattice.readthedocs.io/en/latest/guide/classification/) | 类别标签、类别概率和决策分数 |
| 回归 | [`LatticeRegressor`](https://hachure-lattice.readthedocs.io/en/latest/guide/regression/) | 均值、分位数和预测区间 |
| 联合预测多个目标 | [Lattice-MT](https://github.com/hachure-ai/Lattice-MT) | 同一张表上多个目标的预测结果，可同时包含分类和回归目标 |

> **Lattice 1.1** 已成为hachure-lattice 1.1.0 的默认分类和回归模型。Small 使用 8 个成员，Tiny 默认使用 4 个，可设为 8 个。
> 两种尺寸的回归模型都支持分位数和预测区间。[查看如何选择模型版本](#选择模型版本)。

## 快速上手

在[交互式示例](examples/quickstart.ipynb)中，你可以先根据葡萄酒的化学成分判断酿酒葡萄的品种，
再隐藏一项测量值，看看模型给出的预测区间有多大比例能覆盖真实值。
也可以直接[在浏览器中试用](https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction)。

### 安装

Lattice 需要 Python 3.10 及以上版本和 PyTorch 2.9 及以上版本，支持在 CPU 或 CUDA 设备上推理。
从 PyPI 安装或升级 [`hachure-lattice`](https://pypi.org/project/hachure-lattice/)，在 Python 中用 `lattice` 导入。

```bash
pip install --upgrade "hachure-lattice>=1.1.0"
```

<details>
<summary>从源码安装并启用 CUDA 加速</summary>

```bash
git clone https://github.com/hachure-ai/Lattice.git
cd Lattice
pip install -e .
```

在 Linux 上使用 GPU 推理时，请先安装支持 CUDA 的 PyTorch，再运行 `pip install -e ".[fast]"` 安装 Triton。
CUDA 性能测试使用的是 PyTorch 2.14.1+cu130 和 Triton 3.8.0。

</details>

### 分类与回归

下面的例子使用 scikit-learn 风格的接口，根据葡萄酒的化学成分预测葡萄品种，并输出前三个测试样本的预测类别和各类别的概率。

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
<summary>回归示例与预测区间</summary>

下面的例子先输出预测均值，再用第 10 和第 90 百分位数作为预测区间的下界和上界。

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

首次调用 `fit` 时，Lattice 默认从 Hugging Face 下载[模型权重](#模型权重)并缓存在本地。
如需更小的模型，设置 `model_size="tiny"`。也可以从[魔搭社区（ModelScope）](https://modelscope.cn/models/hachure-ai/Lattice)
下载权重，再通过 `model_path` 指定本地文件。

如果输入是 NumPy 数组，请在调用 `fit` 前用 `clf.categorical_indices` 指定类别列的位置，列索引从 0 开始。
例如，第 3 列和第 8 列是用整数编码的类别时，设置 `clf.categorical_indices = [2, 7]`。

[更多示例](https://hachure-lattice.readthedocs.io/en/latest/examples/) ·
[数据与预处理](https://hachure-lattice.readthedocs.io/en/latest/getting-started/data/) ·
[API 参考](https://hachure-lattice.readthedocs.io/en/latest/reference/api/)

### 选择模型版本

未指定本地权重时，分类和回归都默认下载 **1.1**。如需使用旧版权重，请设置 `model_version="1.0"`。
1.1 提供 [Small](https://huggingface.co/hachure-ai/Lattice/tree/main/v1.1)
或 [Tiny](https://huggingface.co/hachure-ai/Lattice-tiny/tree/main/v1.1) 的分类或回归权重；
魔搭社区（ModelScope）的 [v1.1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-small)
和 [v1.1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-tiny) 目录提供相同的 1.1 权重。

以下示例假设你已经准备好训练特征 `X_train`、测试特征 `X_test`，以及对应的分类标签 `y_class` 和回归目标 `y_numeric`。

```python
from lattice import LatticeClassifier, LatticeRegressor

tiny = LatticeClassifier(model_size="tiny")                  # 默认 4 个成员
tiny8 = LatticeClassifier(model_size="tiny", n_estimators=8)
clf = LatticeClassifier(kv_cache=True)                       # Small，8 个成员
proba = clf.fit(X_train, y_class).predict_proba(X_test)

reg = LatticeRegressor(model_size="tiny", kv_cache=True).fit(X_train, y_numeric)
out = reg.predict(X_test, output_type=["mean", "quantiles"], alphas=[0.05, 0.95])
low, high = out["quantiles"].T
```

如果已有本地权重，可以直接使用 `LatticeClassifier(model_path="default/cls.ckpt")`。
默认的 `model_version="auto"` 会在 `fit` 时根据文件内容识别版本。若显式指定版本，则必须与文件一致。
拟合后可通过 `model_version_` 查看实际加载的版本。

**Lattice 1.1 的功能与限制**

- **回归支持均值、中位数、方差、指定分位数和全部 999 个分位点**。上例用第 5 和第 95 百分位数作为 90% 预测区间的上下界。实际覆盖率需要在留出数据上验证。
- **回归的集成方式与 1.0 一致**。使用 8 个成员时，每个分位点分别去掉最高值和最低值，再取平均，因此均值可能与早期 1.1 有差异。使用 4 个成员时直接取平均。
- 微调、TabEBM 和查看单个成员的预测需要 1.0。
- **分类任务超过 10 类时**，请保持 `kv_cache=False`。此时模型使用混合进制标签嵌入和分层预测，每个集成成员都需要额外执行多次上下文推理。
- **Small 使用 8 个成员，Tiny 默认取前 4 个，也支持全部 8 个**。拟合后可通过 `n_estimators_` 查看实际成员数。一半成员直接对特征做标准化，另一半先取保留符号的立方根，再做标准化。模型自动分批推理，不提供行嵌入。
- **多次使用同一组训练样本进行预测时**，回归和不超过 10 类的分类任务可以设置 `kv_cache=True` 复用上下文。默认的 `kv_cache=False` 会在每次预测时一起处理训练样本和待预测样本。两种模式的数值结果可能略有差异。

<details>
<summary>随机种子、本地权重格式与设备切换</summary>

`random_state="auto"` 在 1.0 中使用随机种子 42，在 1.1 中使用 0。也可以传入整数自行指定。

1.1 支持直接加载 PyTorch 权重字典，也支持加载包含 `state_dict` 和可选字段 `config` 的字典。
保存新文件时，可以在顶层或 `config` 中声明 `lattice_version="1.1"`。
若文件中包含 `model_size`（`"small"` 或 `"tiny"`）和 `task`（`"classification"` 或 `"regression"`），
相应字段的值必须与权重一致。拟合后，`model_size_` 表示识别出的模型规格，`model_config_` 保存权重文件中的配置。
直接加载 PyTorch 权重字典时，`model_config_` 为空。

如果载入的训练上下文保存在 CPU 上，调用 `set_inference_device("cuda")` 会先将模型移到 GPU。
首次预测时再将训练上下文移到 GPU，之后的预测会复用这份上下文。

</details>

## 评测结果

[论文](https://arxiv.org/abs/2612.02229)在 TabArena、TALENT、TabBench-Bio 和 BeyondArena 上评测了 Lattice。
下表列出[论文表 1](https://arxiv.org/html/2612.02229v1#S4.T1) 中 Lattice 1.0 在三个基准上的综合 Elo 评分。
各基准的评分尺度不同，请在同一行内比较两个模型。

| 基准 | 评测范围 | Lattice（约 3,800 万参数） | Lattice-tiny（约 1,000 万参数） |
| --- | --- | ---: | ---: |
| [TabArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=tabarena) | 51 个数据集 | 1,801 | 1,681 |
| [TALENT](https://github.com/LAMDA-Tabular/TALENT) | 262 个数据集 | 2,028.9 | 1,919.0 |
| [TabBench-Bio](https://tabbench-bio.eu/) | 44 个预测目标 | 1,231 | 1,217 |

[![Lattice 概览，包含 TabArena 和 TALENT 上的评测结果与六个预测应用](docs/lattice-overview.png)](docs/lattice-overview.png)

*图 1 上半部分展示了综合 Elo 评分与推理时间（TabArena）、权重文件大小（TALENT）的关系，下半部分展示了 Predictive Harness 的六个应用。*

**Predictive Harness** 为这些应用提供统一的预测接口。每个任务都向模型提供带标签的上下文样本和待预测的查询样本。
详见[基准评测指南](https://hachure-lattice.readthedocs.io/en/latest/benchmarks/)。

## 模型权重

下表列出 **Lattice 1.1** 和 **Lattice 1.0** 的权重，以及 Hugging Face 与魔搭社区（ModelScope）的对应目录。
魔搭社区目录中的文件与 Hugging Face 对应版本的文件相同。

| 模型 | 参数量 | `model_size` | 分类 | 回归 | ModelScope |
| --- | ---: | --- | --- | --- | --- |
| [Lattice 1.1](https://huggingface.co/hachure-ai/Lattice/tree/main/v1.1) | 约 3,800 万 | `"default"` | [v1.1/cls.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/main/v1.1/cls.ckpt) | [v1.1/reg.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/main/v1.1/reg.ckpt) | [v1.1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-small) |
| [Lattice-tiny 1.1](https://huggingface.co/hachure-ai/Lattice-tiny/tree/main/v1.1) | 约 1,000 万 | `"tiny"` | [v1.1/cls.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/main/v1.1/cls.ckpt) | [v1.1/reg.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/main/v1.1/reg.ckpt) | [v1.1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1.1-tiny) |
| [Lattice 1.0](https://huggingface.co/hachure-ai/Lattice/tree/v1.0.1) | 约 3,800 万 | `"default"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/v1.0.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice/blob/v1.0.1/reg.ckpt) | [v1-small](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-small) |
| [Lattice-tiny 1.0](https://huggingface.co/hachure-ai/Lattice-tiny/tree/v1.0.1) | 约 1,000 万 | `"tiny"` | [cls.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/v1.0.1/cls.ckpt) | [reg.ckpt](https://huggingface.co/hachure-ai/Lattice-tiny/blob/v1.0.1/reg.ckpt) | [v1-tiny](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-tiny) |

分类任务下载 `cls.ckpt`，回归任务下载 `reg.ckpt`。例如，将 1.1 分类模型保存到 `v1.1-small/` 目录后，
即可用 `LatticeClassifier(model_path="v1.1-small/cls.ckpt")` 加载；1.0 分类模型对应 `v1-small/cls.ckpt`。
每个权重文件都包含模型架构信息。

## 扩展功能

[功能指南](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/)列出了各个可选模块及其调用方式。

| 模块 | 功能 |
| --- | --- |
| [预测与不确定性](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#prediction-and-uncertainty) | 保形预测区间、预测集、预测分布，以及有序分类、多标签分类、多目标预测、生存分析和计数建模 |
| [决策](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#decisions) | 概率校准、拒绝预测、决策阈值、代价敏感分类 |
| [模型解释](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#explain) | 基于排列的 Shapley 值、部分依赖、累积局部效应（ALE）、特征交互、反事实解释、上下文影响分析 |
| [上下文管理](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#context) | 固定数量或类别均衡的样本选择、近邻检索、核心集、上下文加权、滚动更新、缺失值填补 |
| [数据处理](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#data) | 表结构校验、CSV 和 Parquet 流式预测、文本与日期时间编码、数据漂移报告 |
| [模型适配](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#adapt) | 自训练、按任务微调、知识蒸馏、[采样先验校正](docs/guide/classification.md#imbalanced-classes)、标签偏移校正、单调性约束 |
| [评估与优化](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#evaluate) | 分位数与区间指标、分组评估报告、配对自助法、回测、特征选择、排序、优化、主动学习 |
| [模型集成](https://hachure-lattice.readthedocs.io/en/latest/guide/capabilities/#ensemble) | 集成已拟合的模型、检查集成成员、学习集成权重 |

## 推理选项

下表以 Lattice 1.0 为例。1.1 使用固定的预处理方案，自动管理批大小。

| 选项 | 作用 |
| --- | --- |
| `device="cpu"` | 指定在 CPU 上推理。 |
| `n_estimators` | 设置集成成员数量。 |
| `batch_size=8` | 每批处理 8 个集成成员。设为 `"auto"` 时，内存不足会自动减小批大小并重试。 |
| `kv_cache=True` | 分多批预测时，复用已编码的上下文。 |
| `clf.decision_function(X)` | 返回 softmax 之前的类别分数，可用于归因分析。二分类时返回带符号的一维分数。 |

<details>
<summary>批大小与 KV 缓存位置</summary>

使用固定批大小时，KV 缓存保留在推理设备上。设置 `batch_size="auto"` 时，缓存位置由 `kv_cache_device` 决定。
在 CUDA 上，默认值 `"auto"` 会在缓存大小不超过可回收显存的四分之一时将其放在 GPU 上，否则使用主机端的页锁定内存。
对于小型测试集，将缓存常驻 GPU 时的预测速度约为使用主机端缓存时的两倍。
详见[推理性能指南](https://hachure-lattice.readthedocs.io/en/latest/guide/performance/)。

</details>

<details>
<summary>CUDA 加速与环境变量</summary>

首次启用 CUDA 加速时，Lattice 会在推理所用的 GPU 上比较 Triton 和原生 PyTorch 计算的残差分数与缩放系数。
如果 PyTorch 的 CUDA 版本提供 `aten::_fused_rms_norm`，还可以加速每个块输入端的 LayerNorm、
各注意力头的 Q/K RMSNorm 和 SwiGLU。编码器会抽查 LayerNorm 和 SwiGLU 的输出，检查失败时自动回退到原生 PyTorch 实现。
启用 Q/K 融合时会单独检查数值一致性。

检查结果缓存在当前进程中，编码器的检查结果按 GPU 和模型宽度分别保存。
例如，在 RTX PRO 6000 Blackwell 上搭配 PyTorch 2.9.0 和 Triton 3.5.0 时，检查后会使用原生编码器。

使用向量化实现时，启用 KV 缓存的模型还会合并 SwiGLU 的门控投影与上投影权重，一次完成两项投影，
并在交错块之间复用按行存储的缓冲区。使用 Flash Attention 3 需要 Hopper GPU（sm90）、CUDA 12.3 及以上版本，
以及从 FlashAttention 的 `hopper/` 目录源码编译的 `flash_attn_interface`。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LATTICE_FASTPATH` | `auto` | 设为 `0` 或 `off` 可关闭模型加速。`auto` 会在数值检查通过后为支持 CUDA 加速的模型选择相应的计算内核。 |
| `LATTICE_FASTPATH_KV` | `1` | 设为 `0` 或 `off` 时，启用 KV 缓存的 `fit` 使用即时执行模式的编码器。支持加速的交错模型在自动混合精度（AMP）下还会融合 Q/K 运算与旋转位置编码。 |
| `LATTICE_FUSED` | `0` | 设为 `1` 时，设备自检通过后可在未启用缓存的 AMP 推理中使用更多融合算子，包括旧版实现中可选的 SwiGLU 融合。向量化实现中的块输入、Q/K 和 SwiGLU 内核由 `LATTICE_FASTPATH` 控制。 |
| `LATTICE_TEST_CHUNK_CELLS` | `2000000` | 启用缓存时，限制每次测试前向计算处理的单元格数量（行数 × 特征数），用于控制预测时的内存占用。 |

</details>

## 引用

如果在研究中使用了 Lattice，请引用以下论文。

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

## 许可与致谢

本仓库的代码采用 [Apache License 2.0](LICENSE) 许可。TabICLv2、NVIDIA structured-data-models 等项目的署名信息见 [NOTICE](NOTICE)。
已发布的模型权重采用 [CC BY-NC 4.0（署名—非商业性使用）](https://creativecommons.org/licenses/by-nc/4.0/) 许可。

感谢 TabArena、TALENT、BeyondArena 和 TabBench-Bio 的作者与维护者向研究社区开放这些评测基准。

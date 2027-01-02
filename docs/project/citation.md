# Citation

If Lattice contributes to a publication, please cite the paper.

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

## What to cite for what

| You used | Cite |
| --- | --- |
| The method, the checkpoints, or the reported results | the paper above |
| Only the software | the paper, plus the release tag you installed |
| A downstream benchmark built on Lattice | the paper, plus that benchmark's own citation |

## Recording the exact version

After fitting a classifier named `clf`, record the package version, checkpoint path and model configuration alongside your results.

```python
from importlib.metadata import version

print(version("hachure-lattice"))          # installed version
print(clf.model_path_)                     # resolved checkpoint file
print(clf.model_config_)                   # architecture metadata
```

Record `clf.model_version_` and `clf.n_estimators_` as well. Lattice 1.0 uses
Hub revision `v1.0.1`. The 1.1 downloads use separate pinned revisions for
Small and Tiny. For local weights, include the file checksum.

## License of what you cite

| Artifact | License |
| --- | --- |
| Source code | [Apache-2.0](https://github.com/hachure-ai/Lattice/blob/main/LICENSE) |
| Checkpoints | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) — non-commercial |
| Third-party components | see [NOTICE](https://github.com/hachure-ai/Lattice/blob/main/NOTICE) |

The non-commercial clause on the checkpoints is the one to check before shipping a model
inside a commercial product. Redistributing a saved estimator that embeds the weights
carries the same restriction.

## Acknowledgements

Lattice builds on TabICLv2 and on NVIDIA's structured-data-models; attribution for both
is listed in `NOTICE` and in `src/lattice/_model/LICENSE`. Benchmark results are only
possible because TabArena, TALENT, BeyondArena and TabBench-Bio are publicly available.

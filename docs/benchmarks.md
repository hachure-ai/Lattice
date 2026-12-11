# Benchmarks

The paper evaluates Lattice on four suites. The table below reports overall Elo from
[Table 1 of the paper](https://arxiv.org/html/2612.02229v1#S4.T1) for the two released
checkpoint sizes.

| Benchmark | Evaluation set | Lattice (~38M) | Lattice-tiny (~10M) |
| --- | --- | ---: | ---: |
| [TabArena](https://huggingface.co/spaces/TabArena/leaderboard?tab=tabarena) | 51 datasets | 1,801 | 1,681 |
| [TALENT](https://github.com/LAMDA-Tabular/TALENT) | 262 datasets | 2,028.9 | 1,919.0 |
| [TabBench-Bio](https://tabbench-bio.eu/) | 44 prediction targets | 1,231 | 1,217 |
| BeyondArena | – | reported in the paper | reported in the paper |

Each benchmark uses its own rating scale, so numbers are only comparable within a row.
Elo is a relative quantity: it says how a model did against the pool of baselines that
benchmark evaluates, not how accurate it is in absolute terms.

<figure class="lattice-figure" markdown>
![Lattice overview](lattice-overview.png)
<figcaption>
Top: overall Elo against inference time per 1k rows on TabArena, and against
checkpoint size on TALENT. Bottom: six applications of the Predictive Harness.
</figcaption>
</figure>

## What each suite measures

**TabArena** is a living benchmark for tabular machine learning with a curated
collection of datasets, fixed splits and a leaderboard built from pairwise
comparisons. Its value here is that it was designed after tabular foundation models
existed, so it includes strong baselines and a realistic tuning protocol.

**TALENT** aggregates 262 datasets across binary and multi-class classification and
regression, with a common preprocessing and evaluation pipeline. It is the broadest of
the four, which makes it the most useful single number for "how does this model behave
on average".

**TabBench-Bio** targets biomedical prediction tasks — 44 prediction targets built from
biological data. It is the interesting stress test for a general tabular model, because
the feature semantics and sample sizes differ sharply from the tabular benchmarks the
model family grew up on.

**BeyondArena** extends the comparison beyond classical tabular tasks. The paper
reports its results; the numbers are not reproduced here because the suite reports on a
different scale from the three above.

## Reading the two sizes

The tiny checkpoint keeps roughly 10M parameters and loses between 5 and 6 percent of
relative Elo on the large suites. That is a small penalty for a quarter of the weights:

- choose **tiny** when inference runs on CPU, when many estimators are alive at once, or
  when you are iterating on a pipeline rather than on accuracy,
- choose **default** for reported results and for final models.

Because both checkpoints share the API, the choice is one argument — and it is a
reasonable axis in a search grid when fits are cheap for your data.

## Caveats

- Elo differences of a few points are within the noise of a bootstrap over datasets.
  Treat a 1,790 versus 1,801 comparison as a tie.
- Rankings depend on the baseline pool and on the tuning budget given to each method.
  Read the paper's protocol section before comparing numbers across publications.
- Inference time is measured per 1k rows on specific hardware, so the horizontal axis of
  the figure is indicative rather than a promise about your machine.
- These numbers describe the released checkpoints, not a model you refit. In-context
  behaviour depends on the support set you supply.

## Reproducing

The release does not ship benchmark scripts; the evaluation protocols are those of the
public suites, and each suite documents its own harness. To reproduce a single number:

1. install the pinned checkpoint (`model_size="default"` or `"tiny"`),
2. run the suite's harness with Lattice exposed as a scikit-learn estimator — the
   estimators implement the standard contract, so no adapter is needed,
3. pass `kv_cache=True` and `batch_size="auto"` to keep repeated scoring tractable,
4. keep `random_state` fixed and record the Lattice version alongside the result.

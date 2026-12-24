# Capabilities

Everything below is opt-in. The core estimator stays `LatticeClassifier` /
`LatticeRegressor`; the helpers are grouped by the question they answer and are
imported from their package:

```python
from lattice.prediction.conformal import ConformalRegressor
from lattice.explain.inspection import grouped_permutation_importance
```

Every entry point accepts ordinary NumPy arrays, pandas DataFrames, or fitted
Lattice estimators, and none of them changes the core prediction path.

## Prediction and uncertainty

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `prediction.conformal` | `ConformalRegressor` | Split conformal intervals around a fitted regressor |
| `prediction.weighted_conformal` | `WeightedConformalRegressor` | Intervals under covariate shift, with sample weights |
| `prediction.cv_plus` | `CVPlusRegressor` | CV+ intervals from cross-validated residuals |
| `prediction.prediction_sets` | `ConformalClassifier` | Conformal prediction sets for binary and multiclass labels |
| `prediction.quantile_calibration` | `PITCalibratedRegressor` | Recalibrate regression quantiles on a held-out sample |
| `prediction.distributions` | `PredictiveDistribution`, `predict_distribution` | Reusable predictive distributions from fitted quantiles |
| `prediction.mixture` | `MixturePredictiveDistribution`, `predict_mixture_distribution` | Weighted mixture CDFs and quantiles across ensemble members |
| `prediction.uncertainty` | `RegressionUncertainty`, `predict_regression_uncertainty`, `decompose_regression_uncertainty` | Variance decomposition between members and within each member |
| `prediction.ordinal` | `OrdinalClassifier` | Cumulative ordinal classification for ordered labels |
| `prediction.multilabel` | `MultilabelClassifier` | Independent binary models for non-exclusive labels |
| `prediction.multioutput` | `MultiTargetRegressor` | Multi-target regression with marginal quantiles per target |
| `prediction.multi_target_classifier` | `MultiTargetClassifier` | Independent multiclass targets with separate probability columns |
| `prediction.survival` | `DiscreteTimeSurvival` | Discrete-time survival prediction with right censoring |
| `prediction.counts` | `CountRegressor` | Exposure-aware nonnegative integer counts with discrete intervals |
| `prediction.anomaly` | `ConditionalAnomalyDetector` | Conditional outlier scores for numeric tables |
| `prediction.mixed_anomaly` | `MixedAnomalyDetector` | Rank complete mixed rows by conditional log density across column orders |

## Decisions

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `decisions.calibration` | `TemperatureScaledClassifier` | Post-hoc probability calibration |
| `decisions.probability_calibration` | `ProbabilityCalibrator` | Fit temperature or binary Platt scaling directly on held-out probabilities |
| `decisions.abstention` | `calibrate_abstention`, `CalibratedAbstention`, `SelectivePredictions` | A calibrated reject option with coverage/risk trade-offs |
| `decisions.decision` | `BinaryDecisionThreshold` | Opt-in decision thresholds on fitted probabilities |
| `decisions.costs` | `CostSensitiveDecision` | Cost-sensitive labels from classifier probabilities |
| `decisions.reliability` | `classification_calibration`, `CalibrationReport` | Reliability and calibration summaries |

## Explain

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `explain.explain` | `permutation_shap_values`, `ShapleyExplanation` | Local permutation Shapley values |
| `explain.inspection` | `grouped_permutation_importance` | Grouped permutation importance |
| `explain.effects` | `partial_dependence`, `FeatureEffects` | Partial dependence and individual response curves |
| `explain.ale` | `accumulated_local_effects`, `AccumulatedLocalEffects` | First-order accumulated local effects |
| `explain.interactions` | `feature_interactions`, `FeatureInteraction` | Pairwise interaction scores |
| `explain.context_influence` | `context_influence`, `ContextInfluence`, `ContextRemoval` | How individual or grouped context rows affect held-out scores |
| `explain.counterfactuals` | `find_counterfactuals`, `CounterfactualSearch` | Nearby counterfactuals inside a feasible candidate pool |
| `explain.conditional_randomization` | `conditional_randomization_test` | Conditional randomization tests against a fixed predictor |

## Context

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `context.context` | `select_context_indices`, `ContextBudgetClassifier`, `ContextBudgetRegressor` | Fixed-size context selection under a budget |
| `context.balanced_context` | [`BalancedContext`](classification.md#imbalanced-classes) | Share a fixed budget across classes without repeating rows |
| `context.quantile_context` | `select_quantile_context` | Sample regression support across target quantile bins |
| `context.retrieval` | `LocalContextClassifier`, `LocalContextRegressor` | Nearest-neighbor context selection per query |
| `context.coreset` | `select_representative_context`, `ContextCoreset` | Representative labeled rows from numeric embeddings |
| `context.kmeans_context` | `select_kmeans_context` | Cluster training rows with optional per-class quotas |
| `context.weighted_context` | `fit_weighted_context`, `weighted_context_indices` | Approximate sample weighting through replicated rows |
| `context.sample_imputation` | `sample_imputation` | Sample missing cells from fitted class probabilities and numerical distributions |
| `context.rolling` | `RollingContextClassifier`, `RollingContextRegressor` | Bounded recent window with incremental updates |
| `context.tabebm` | `TabEBM` | Class-conditional numerical sampling using input gradients of a frozen checkpoint |
| `context.sampling` | `ConditionalTabularSampler` | Autoregressive sampling of numeric tables |
| `context.mixed_sampling` | `MixedTabularSampler` | Generate mixed tables with conditional class probabilities and quantiles |
| `context.impute` | `LatticeImputer` | Conditional imputation for numeric and categorical columns |
| `context.conditional` | `ConditionalPredictor` | Fit a reusable column predictor from observed training targets |

## Data

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `data.schema` | `InputSchema`, `ColumnSchema`, `SchemaIssue` | Infer, save, and enforce input expectations for DataFrames |
| `data.streaming` | `predict_file`, `iter_file_predictions`, `FilePredictionResult` | Batched predictions straight from CSV and Parquet files |
| `data.text` | `TextColumnEncoder` | Character n-gram features for text columns |
| `data.temporal` | `DateTimeColumnEncoder` | Calendar and elapsed-time features for datetime columns |
| `data.drift` | `feature_drift_report`, `FeatureDrift` | Compare incoming features with a reference table |

## Adapt

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `adapt.self_training` | `fit_self_training`, `SelfTrainingResult`, `PseudoLabelRound` | Validation-aware pseudo-labeling rounds |
| `adapt.finetuning` | `finetune_classifier`, `finetune_regressor`, `FineTuningResult` | Episodic fine-tuning of released checkpoints |
| `adapt.distillation` | `distill_classifier`, `distill_regressor`, `DistilledClassifier` | Standalone scikit-learn students trained on Lattice predictions |
| `adapt.soft_targets` | `distill_predictions` | Train a standalone student using blended labels and cached teacher predictions |
| `adapt.label_shift` | `LabelShiftClassifier` | New class priors from an unlabeled target sample |
| `adapt.prior_correction` | [`PriorCorrectionClassifier`](classification.md#imbalanced-classes) | Restore training priors after balancing, with optional SMOTE |
| `adapt.target_transform` | `TargetTransformedRegressor` | Monotone target transformations for quantiles |
| `adapt.monotonic` | `MonotonePredictor`, `MonotoneConstraint` | Monotonic constraints on a fitted scalar predictor |

## Evaluate

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `evaluate.metrics` | `quantile_metrics`, `interval_metrics`, `QuantileMetrics`, `IntervalMetrics` | Quantile and interval scoring |
| `evaluate.uncertainty_report` | `uncertainty_report`, `UncertaintyReport` | Reliability and empirical coverage grouped by set size or interval width |
| `evaluate.slices` | `evaluate_slices`, `SliceReport`, `SliceMetrics` | Overall and per-slice metrics for existing predictions |
| `evaluate.label_quality` | `label_quality`, `LabelQuality` | Rank suspected label errors from held-out classification or regression predictions |
| `evaluate.model_comparison` | `paired_bootstrap_comparison`, `PairedModelComparison` | Paired bootstrap intervals for score differences |
| `evaluate.backtest` | `rolling_origin_backtest`, `RollingBacktest` | Rolling-origin evaluation for multi-step forecasts |
| `evaluate.oof` | `oof_predict`, `OOFResult` | Held-out probabilities or point predictions in original row order |
| `evaluate.forecast` | `LatticeForecaster` | Direct multi-step forecasting |
| `evaluate.feature_selection` | `select_feature_groups`, `FeatureSelectionResult` | Grouped backward selection with cross-validation |
| `evaluate.ranking` | `PairwiseRanker` | Pairwise learning to rank on fitted scores |
| `evaluate.optimization` | `expected_improvement` | Acquisition scores for candidate selection |
| `evaluate.active_learning` | `select_classification_queries`, `select_regression_queries`, `QueryBatch` | Rows worth annotating next |

## Ensemble

| Module | Entry points | What it gives you |
| --- | --- | --- |
| `ensemble.ensembles` | `FittedClassifierEnsemble`, `FittedRegressorEnsemble` | Weighted combinations of already-fitted predictors |
| `ensemble.adaptive` | `predict_adaptive`, `AdaptivePrediction` | Run additional predictors only on rows selected by first-stage disagreement |
| `ensemble.ensemble_members` | `predict_ensemble_members`, `ClassifierMemberPredictions` | Per-member predictions and disagreement |
| `ensemble.disagreement` | `predict_disagreement`, `EnsembleDisagreement` | Weighted Jensen-Shannon divergence or standard deviation across fitted models |
| `ensemble.ensemble_weights` | `learn_ensemble_weights`, `EnsembleWeights` | Weights learned from held-out predictions |
| `ensemble.oof_ensemble` | `fit_oof_ensemble`, `OOFEnsemble` | Learn weights on shared folds and refit a deployable ensemble |

## Where to go next

- [Examples](../examples.md) — runnable scripts for the most common workflows.
- [API reference](../reference/api.md) — the four names exported from `lattice`.
- [Interpretability](interpretability.md) and [Black-box optimization](optimization.md) — longer guides for two of the groups above.

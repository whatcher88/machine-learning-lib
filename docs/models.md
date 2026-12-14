# Local models and reports

Choose the problem in the recipe. The same `BasePipeline` fits preprocessing on the training fold, passes the transformed rows to one estimator, then applies optional calibration and ordered postprocessors. The problem defines the output contract. Use `predict(X, context=...)` for every model.

| Problem | Label | Prediction |
|---|---|---|
| `binary` | A condition or a column with an explicit positive class | `probability` for the positive class |
| `multiclass` | A column with ordered classes | `probabilities` with one column per class in that order |
| `regression` | A numeric column, optionally with units and scale | `value` |

The prediction index preserves the input keys. `predictions.fields` also exposes named intermediate outputs. A loaded model carries the input and output schemas.

## Choose an estimator

| Recipe name | Install extra | Feature handling | Fit diagnostics |
|---|---|---|---|
| `logistic_regression`, `linear_regression` | Core | Numeric, encode categories in the pipeline | See the result for availability |
| `random_forest` | Core | Numeric or encoded, all three problems | Native importance |
| `catboost`, `lightgbm`, `xgboost` | Same name as estimator | Mixed numeric and categorical, all three problems | History and native importance |
| `tabular_mlp` | `torch` | Finite numeric inputs and categorical embeddings, all three problems | History and retained weights |

For a forest, put `one_hot_encoder` in the categorical column group. For a native booster, leave categorical columns available to the adapter. Each fit learns the vocabulary from its training rows. Numeric columns can have a separate sequence of imputation and scaling steps. See the [mixed input tests](../tests/models/test_parity.py).

The following fragment fits a multiclass model using an existing time-based split. Supply the source, key, periods and split in the enclosing recipe.

```yaml
problem: multiclass
dataset:
  features: [signal, region]
  label: {column: outcome, classes: [red, blue, green], horizon_days: 1}
pipeline:
  estimator:
    name: catboost
    parameters: {iterations: 5, depth: 3}
trainer:
  seed: 101
  strategy: {optimize: log_loss}
  inner_validation_days: 2
evaluation:
  metrics: [{name: log_loss}, {name: accuracy}]
  weight_by: volume
  segments: [region]
tasks:
  train:
    outputs: {predictions: true, training_history: true, feature_importance: true}
```

`dataset.weight_column` controls fitting. `evaluation.weight_by` controls scoring. A requested diagnostic that the estimator cannot produce has an `unavailable` status. Read saved tables with `result.table("training_history")`, `result.table("feature_importance")` or `result.table("segments", dimension="region")`.

## Use a neural network

For the same multiclass example, replace the estimator and trainer sections as follows.

```yaml
pipeline:
  estimator:
    name: tabular_mlp
    parameters: {hidden: [10], dropout: 0.0, embedding_dim: 4}
trainer:
  seed: 101
  strategy: {optimize: log_loss}
  inner_validation_days: 2
  max_epochs: 3
  patience: 2
  loader: {batch_size: 12, shuffle: true}
  optimization:
    loss: cross_entropy
    optimizer: {name: adamw, lr: 0.01}
```

The adapter sends numeric and boolean columns in fitted order, then a categorical tensor if needed. Missing and unseen values have separate codes. The trainer restores the best stopping checkpoint. For a project network, export a registered `TorchEstimator` from the project estimators package and declare `machine-learning-lib[torch]` in its wheel dependencies. The [example networks](../tests/models/network_ml/estimators/__init__.py) show binary logits and probability outputs. The adapter applies the probability link once.

## Calibrate scores and correct forecasts

Reserve disjoint periods for stopping, calibration and correction before validation and test. Set the label horizon and availability fields so every fitted stage sees mature outcomes. Inspect `plan["partitions"]["windows"]` for the first and last date used by each stage.

- [Platt calibration](design.md#calibration-by-dimension) fits a global binary mapping. With `scope: by_dimension`, declare the routing column in `dataset.inference_context`. Groups without enough examples of either class, missing values and unseen groups use the global mapping.
- [Unit correction](design.md#correcting-pc-factory-forecasts) consumes a frozen upstream forecast. By default `unit_bias` preserves `raw_units` and adds `units`. It learns observed total divided by forecast total. A zero global forecast total uses a factor of one. Sparse groups and groups with zero forecast totals use the global factor.
- Supply the observed outcome only at fit time. Compare uncorrected, global and grouped policies on the same later rows before deciding whether to use correction. The [synthetic composite](../tests/calibration/test_composite.py) checks both total bias and row error.

## Change a report

Use the [quickstart report](../README.md#add-a-report-to-a-saved-run) to change a breakdown. The report may group by a column or define overlapping named conditions on keys, features and evaluation context. It records counts, coverage, overlap and reasons for undefined metrics.

For `recall_at_1pct_fpr`, the `nearest` policy selects the attainable global false-positive rate closest to 1%, keeping score ties together. It favors higher recall at equal distance. The achieved rate can exceed 1%. Each segment uses the original threshold. The [operating-point tests](../tests/evaluation/test_operating_point.py) include the arithmetic for a weighted example.

With `source_run_id`, supply the original snapshot, including the original frame for an in-memory source. Replay verifies the scoring population and original metrics, saves a linked evaluation, and leaves the model and previous reports intact. See the [public API and CLI tests](../tests/api/test_model_reports.py).

# Local models and reports

Choose the problem in the recipe. The same [`Pipeline`](python.md#choose-a-problem) fits preprocessing on the training fold, passes the transformed rows to one estimator, then applies optional calibration and ordered postprocessors. The problem defines the output contract. Use `predict(X, context=...)` for every model.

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
| `random_forest_classifier`, `random_forest_regressor` | Core | Numeric or encoded | Native importance |
| `catboost_classifier`, `catboost_regressor` | `catboost` | Native categorical columns | History and native importance |
| `lightgbm_classifier`, `lightgbm_regressor` | `lightgbm` | Mixed numeric and categorical | History and native importance |
| `xgboost_classifier`, `xgboost_regressor` | `xgboost` | Mixed numeric and categorical | History and native importance |
| `finished_forecast` | Core | Exactly one numeric column, which it returns as the prediction | None |
| `tabular_mlp`, `ft_transformer` | `torch` | Finite numeric inputs and categorical embeddings, all three problems | History and retained weights |

Choose a classifier for `binary` or `multiclass` and a regressor for `regression`. You can also supply the family name, such as `catboost`. Validation resolves it using `problem`. A conflicting choice or an unsupported problem fails before fitting. Run `ml components --kind estimator --json` for the supported problems and `ml validate MODEL --show-resolved --json` for the concrete class path.

For CatBoost regression, `loss_function` sets the training objective. It accepts `rmse` (the default) or `mae`, as well as their uppercase spellings. The optional `eval_metric` independently selects the metric for monitoring and early stopping. For example, fit absolute error and monitor root mean squared error with

```yaml
pipeline:
  estimator:
    name: catboost_regressor
    parameters: {loss_function: mae, eval_metric: rmse}
```

Units sold have many zeros and a few large values. Two settings suit them:

- `loss_function: tweedie` with `variance_power` between 1 and 2 (1.5 by default). A value near 1 expects fewer extremes. It predicts units and cannot be combined with `eval_metric`.
- `log_target: true` learns the logarithm of one plus the units and still predicts units. It works with `rmse` and `mae`, and the training curve is then in logarithms.

Use `finished_forecast` to score a forecast that already exists, such as one saved by another system or several models joined into one. Fitting learns nothing. An empty or negative forecast is an error, so a missing row never counts as zero.

For a forest, put `one_hot_encoder` in the categorical column group. For a native booster, leave categorical columns available to the adapter. Each fit learns the vocabulary from its training rows. Numeric columns can have a separate sequence of imputation and scaling steps. See the [mixed input tests](../tests/models/test_parity.py).

The following fragment fits a multiclass model using an existing time-based split. Use integer class IDs in the prepared snapshot. Supply the source, key and time-based split in the enclosing recipe. Reserve test rows in the source for final evaluation.

```yaml
problem: multiclass
dataset:
  features: [signal, region]
  label: {definition: outcome_id, dtype: int}
pipeline:
  estimator:
    name: catboost_classifier
    parameters: {iterations: 5, depth: 3, eval_metric: log_loss}
trainer:
  seed: 101
  gap_days: 1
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

When a [leaderboard file has a `metrics` block](experiments.md#a-file-with-a-metrics-block), it sets the metrics and the objective of every config on it. Such a config leaves out `evaluation` and `trainer.strategy`, and every run saves its predictions and its training history.

Two built-in metrics compare totals of a regression. `bias` is the total forecast divided by the total answer, minus one. It has no better side, so it cannot be an objective or a tie-break. `wape` is the sum of the absolute errors divided by the total answer, and lower is better. Both are undefined when the answer adds up to zero or less. Neither takes scoring weights.

`trainer.weight_by` controls fitting. `evaluation.weight_by` controls scoring. A requested diagnostic that the estimator cannot produce has an `unavailable` status. Read saved tables with `result.table("training_history")`, `result.table("feature_importance")` or `result.table("segments", dimension="region")`.

For boosters, `eval_metric` controls the native training history and stopping criterion. Binary classifiers accept `log_loss` or `auc`, multiclass classifiers accept `log_loss`, and regressors accept `mae` or `rmse`. Omit it for the framework default. The native training loss, stopping criterion and final evaluation metric have separate roles. For example, a CatBoost regressor can minimize squared error during training, stop on MAE and report a project-defined forecast cost.

The [visits recipe](../tests/fixtures/visits/templates/visits.yaml) uses `eval_metric: log_loss` for native stopping and `binary_log_loss` to evaluate the final calibrated probability. The existing `log_loss` evaluation metric consumes an ordered class matrix. The `threshold` postprocessor adds `label` at an inclusive cutoff, preserving both `raw_probability` and `probability` when calibrated. It uses the fitted positive class even if that class comes first. See the [same fit in Python](python.md#fit-the-same-catboost-model-directly).

## Prepare mixed features

The following column groups give a forest numeric inputs. For native categorical models, omit the ordinal encoder to keep the grouped strings available for categorical splits or embeddings.

```yaml
pipeline:
  preprocessors:
    - columns: [price]
      steps: [{name: constant_imputer, parameters: {value: -1}}]
    - columns: [flag]
      steps: [{name: constant_imputer, parameters: {value: false}}]
    - columns: [branch]
      steps:
        - {name: constant_imputer, parameters: {value: unknown}}
        - {name: rare_categories, parameters: {min_count: 6}}
        - {name: ordinal_encoder}
```

`rare_categories` pools strings seen fewer than `min_count` times in the training fold. The default label `__rare__` is reserved. A new string passes through to the next stage. `ordinal_encoder` assigns 0 to missing values, 1 to unseen values and 2 onward to sorted training levels. Imputation runs first in this example, so a missing branch becomes the string `unknown` before grouping. See [fitted transform tests](../tests/fit/test_shared_transforms.py).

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

The adapter sends numeric and boolean columns in fitted order, then a categorical tensor if needed. Missing and unseen values have separate codes. The trainer restores the best stopping checkpoint. For a project network, export a registered `TorchEstimator` from the project estimators package and declare `machine-learning-lib[torch]` in its wheel dependencies. The [example networks](../tests/models/network_ml/estimators/sales_net.py) show binary logits and probability outputs. The adapter applies the probability link once.

For attention across the features of each row, replace the MLP with the following estimator. The embedding dimension must be divisible by the number of heads.

```yaml
pipeline:
  estimator:
    name: ft_transformer
    parameters:
      embedding_dim: 8
      num_heads: 2
      depth: 1
      hidden: [8]
      residual: true
      dropout: 0.0
```

Both [networks](../src/machine_learning_lib/pipeline/estimators/torch/networks/__init__.py) use the same [embedding and dense blocks](../src/machine_learning_lib/pipeline/estimators/torch/modules/__init__.py). The transformer tokenizes numeric columns as well, then combines the encoded features with the raw numeric inputs. `residual: true` adds skip connections to the hidden layers of either network.

## Calibrate scores and correct forecasts

Reserve disjoint periods for stopping, calibration and correction before validation and test. Set the label horizon and availability fields so every fitted stage sees mature outcomes. Inspect `plan["partitions"]["windows"]` for the first and last date used by each stage.

- [Platt calibration](design.md#calibration-by-dimension) fits a global binary mapping. With `scope: by_dimension`, declare the routing column in `dataset.inference_context`. Groups without enough examples of either class, missing values and unseen groups use the global mapping.
- [Unit correction](design.md#correcting-pc-factory-forecasts) consumes a frozen upstream forecast. By default `unit_bias` preserves `raw_units` and adds `units`. It learns observed total divided by forecast total. A zero global forecast total uses a factor of one. Sparse groups and groups with zero forecast totals use the global factor. `prior_units` adds that many units with the global factor to each group, so small groups stay close to it. A group with a zero forecast then gets its own factor too. `min_factor` and `max_factor` limit every factor.
- `ml.rolling_unit_bias` returns the factor that was known on each date of a table of past forecasts. A date learns only from forecasts whose `days` have ended, and from the last `dates` of them. Without any, the factor is one.
- Supply the observed outcome only at fit time. Compare uncorrected, global and grouped policies on the same later rows before deciding whether to use correction. The [synthetic composite](../tests/calibration/test_composite.py) checks both total bias and row error.

## Score a finished forecast

`unit_forecast` is a built-in evaluator for units by date, product and place. Name the columns in `dataset.context`.

```yaml
evaluation:
  metrics:
    - name: unit_forecast
      parameters: {date: day, product: item, main: in_stock, populations: [restocked]}
```

`main` is a true or false column with the rows that decide the ranking. It returns

| Score | Meaning |
|---|---|
| `rmse` | Root mean squared error |
| `total_vs_sales` | Forecast divided by units sold, minus one. `0.3` is 30% too many. It has no better side, so it cannot decide a ranking |
| `absolute_error_share` | Sum of the absolute errors divided by the units sold |
| `company_error_share` | The same, after adding up the places of each date and product |
| `weekly_miss` | Average over the dates of how far the total is from the units sold |

The first three are repeated for each column in `populations` and for `all_rows`, for example `rmse_restocked`.

## Change a report

Use the [quickstart report](../README.md#add-a-report-to-a-saved-run) to change a breakdown. The report may group by a column or define overlapping named conditions on keys, features and evaluation context. It records counts, coverage, overlap and reasons for undefined metrics.

For `recall_at_1pct_fpr`, the `nearest` policy selects the attainable global false-positive rate closest to 1%, keeping score ties together. It favors higher recall at equal distance. The achieved rate can exceed 1%. Each segment uses the original threshold. The [operating-point tests](../tests/evaluation/test_operating_point.py) include the arithmetic for a weighted example.

With `source_run_id`, supply the original snapshot, including the original frame for an in-memory source. Replay verifies the scoring population and original metrics, saves a linked evaluation, and leaves the model and previous reports intact. See the [public API and CLI tests](../tests/api/test_model_reports.py).

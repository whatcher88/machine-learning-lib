# Cross-validation

Use `cross_validation` to measure how a recipe performs across independent fits. Each fit gets a fresh pipeline and trainer. The local task produces one run, one fold table and one summary. Use `train` separately to publish a reusable model.

## Run the example

Follow the [quickstart](../README.md#try-the-local-fixture) to set `ML_PROJECT` to a writable copy of the example project. The [baseline YAML](../tests/fixtures/example/templates/example.baseline.yaml) includes both tasks. Its CV block reads as follows.

```yaml
tasks:
  cross_validation:
    folds: 2
    splitter: forward_time
    gap_days: 1
    outputs:
      predictions: true
      feature_importance: true
```

An agent can inspect the planned keys and then run the same request.

```sh
ml validate example.baseline --task cross_validation --request-id demo-cv --show-resolved --json
ml run example.baseline --task cross_validation --request-id demo-cv --json
```

Use the returned `run_id` in the inspection commands.

```sh
ml inspect CV_RUN_ID --json
ml table CV_RUN_ID folds --json
ml table CV_RUN_ID predictions --json
```

The Python API opens the same project. Repeating the same request ID returns the stored run.

```python
import machine_learning_lib as ml

cv = ml.run("example.baseline", task="cross_validation", request_id="demo-cv")
folds = cv.table("folds")
print(folds[["fold", "train_rows", "validation/units_mae", "test/units_mae"]])
print(cv.headline)
print(cv.table("predictions").xs(0, level="fold"))
assert cv.model_uri is None
```

The example uses one day of label history. The first fit uses January 1–2 and validates on January 4–6. The second fit uses January 1–5 and validates on January 7–9. January 10 falls inside the test gap. Both models score January 11–14.

| Fold | Training rows | Validation rows | Test rows | Validation MAE | Test MAE |
|---|---:|---:|---:|---:|---:|
| 0 | 2 | 3 | 4 | 0.27497 | 0.49075 |
| 1 | 5 | 3 | 4 | 0.45279 | 0.46752 |

The mean test MAE is about 0.47913 units. The sample standard deviation across the two scores is about 0.01642. The four orders are counted once in population reports. The prediction table contains eight rows because each model predicts on each order. A mean of predictions would measure an ensemble.

## Plan folds

CV uses the whole eligible `train_period` before reserving fold-specific fit windows. The single holdout’s validation condition, start and size do not select CV rows. Specify at least two folds and choose a splitter explicitly.

| `splitter` | Validation assignment | Required inputs |
|---|---|---|
| `forward_time` | Expanding training prefix and disjoint whole-day validation blocks. The initial prefix absorbs any remainder. | `dataset.split.time_col` |
| `random` | Shuffle the canonically ordered training pool once and hold out each row once | Optional `dataset.split.seed`, default 0 |
| `stratified` | Shuffle by class and preserve proportions across folds | Classification labels with at least one example per class per fold, optional split seed |
| `grouped` | Keep each group entirely on one side of each outer fold | A non-null `dataset.split.group_column` |

Use forward time for chronological validation. At each temporal boundary, apply the largest of the label horizon, trainer gap and CV gap once. Enforce declared outcome availability. Reserve correction, calibration and early stopping backwards from the boundary. Fit preprocessing on the remaining training rows, then apply training filters and sampling. An invalid window fails planning. Validation and test rows stay outside each trainer call.

The resolved plan records the shared test keys in `partitions.partitions.test` and each fold’s assignments and exclusions in `partitions.folds`. The membership fingerprint changes with the assignments. The scoring fingerprint hashes the scored keys, labels, scoring weights, required evaluation context and scoring policy. Changing only the fold count preserves that fingerprint.

## Read the CatBoost reports

Use the [visits setup](python.md#run-a-managed-experiment) with its original [template](../tests/fixtures/visits/templates/visits.yaml) to try mixed numeric and categorical features, undersampling, early stopping and Platt calibration. Each fold reserves 400 stopping and 400 calibration rows. The remaining training batches contain 200 and 1,200 sessions before sampling.

```sh
ml run visits --task cross_validation --request-id visits-cv --json
ml table CV_RUN_ID training_history --json
ml table CV_RUN_ID feature_importance --json
ml table CV_RUN_ID segments --dimension channel --json
```

`folds` contains a zero-based fold number, `point_id`, split sizes and individual scores. Requested histories and importance tables carry the same fold and point IDs. The example requests the highest-ranked feature per fit. Unavailable diagnostics carry a reason in `diagnostics.folds`. `selected` and `all` include the same fits for CV.

`segments` reports the mean, sample standard deviation, valid fold count and any undefined reasons per segment and metric. It counts the shared population once. `fold_segments` retains individual reports, including any fold-specific operating points. An undefined optional metric stays out of the overall decision metrics. A missing or nonfinite objective or tie-break fails the task.

## Shared summary

The top-level `headline` in `ml run` and `ml inspect` corresponds to `RunResult.headline` in Python and `summary.headline` in DuckDB. This excerpt illustrates the baseline run with rounded values.

```json
{
  "task": "cross_validation",
  "selected_point": "all_folds",
  "metrics": {"validation/units_mae": 0.36388, "test/units_mae": 0.47913},
  "headline": {
    "metric": "units_mae",
    "value": 0.47913,
    "direction": "min",
    "best_point": "all_folds",
    "aggregation": "mean",
    "fits": 2,
    "std": 0.01642,
    "comparability_key": null
  },
  "model_uri": null
}
```

Test-scored `train` and `evaluate` runs use `single`, one fit and a null deviation. Validation-only runs have a null headline. Local scores have a null comparison key until a leaderboard verifies the reference recipe, version and scoring fingerprint. A score by itself establishes no ranking eligibility.

The [versioned fixture](../tests/fixtures/experiments/summaries-v1.json) contains synthetic examples for ranking and tracking. Its comparison keys stand for verified groups. The `evidence`, `expected_ranks` and `excluded` sections are test expectations. The fixture includes a failed search attempt and retry with distinct run IDs, two tied scores, a diagnostic, an incomplete result, an opt-out and an incompatible maximization objective. The local CV executor rejects incomplete scores before publication.

## Next integrations

The local [executor](../src/machine_learning_lib/tasks/cross_validation.py) fits the folds sequentially and retains fitted models in memory through the validation pass. Future search tasks can call `fit_point` for each candidate and `score_point` only for the validation winner. Keep the current best point and release other models. Tuning, feature selection, curves, leaderboard verification and W&B publication remain on the [Milestone 3 plan](implementation.md#milestone-3--search-shared-ranking-and-agents).

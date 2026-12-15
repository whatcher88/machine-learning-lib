# Experiments and cross-validation

Follow the [nine-task walkthrough](task-examples.md) for an agent prompt, runnable CLI and Python examples, and the equivalent loops using Python objects.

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

## Compare the search with training

Follow [the quickstart](../README.md#try-the-local-fixture) and [run both recipes](../README.md#compare-experiments-on-a-leaderboard). With `ML_PROJECT` still set, use the train ID for `BASELINE` and the validation curve ID for `CANDIDATE`.

```sh
ml db status --json
ml runs --template example.search --status completed --limit 5 --json
ml compare CANDIDATE BASELINE --segments --json
ml folds CANDIDATE --json
ml table CANDIDATE folds --limit 6 --json
```

For this synthetic example the train run scores about 0.46752 units MAE. The grid winner scores 0.47913 with a sample deviation of 0.01642. Its test error is about 0.01161 units higher. Compare returns candidate minus baseline and lists mismatches when a delta would be misleading. Validation selected the winning point before any test scoring. Four of the six fold rows have no test values.

Python can reuse the CLI runs by supplying the same request and agent IDs.

```python
import machine_learning_lib as ml

base = ml.run("example.search", agent="baseline", request_id="units-train")
curve = ml.run("example.search", task="validation_curves", agent="search", request_id="units-grid")
print(ml.compare_runs(baseline_run_id=base.run_id, run_id=curve.run_id, segments=True))
print(ml.fold_summary(curve.run_id))
print(ml.leaderboard("units")["agents"])
```

The [template](../tests/fixtures/example/templates/example.search.yaml) includes all the local experiments. Use `ml run example.search --task TASK --agent search --json` for another task. Only `train` returns a reusable fitted model.

| Task | How the reported point is chosen |
|---|---|
| `cross_validation` | Use all planned folds for a single recipe |
| `validation_curves` | Compare declared parameter values on validation |
| `tune` | Sample a finite grid with Optuna and compare trials on validation |
| `feature_selection` | Compare subsets after eliminating low-importance features |
| `learning_curves` | Report the nominated fraction of the training batch |
| `time_learning_curves` | Report the nominated trailing window in days |
| `adversarial_validation` | Diagnose population differences and inspect the `drift` table. No competition score |

Install `python -m pip install --no-build-isolation '.[optuna]'` from the repository root before using `tune`. The other tasks work with the core installation.

### Competition rules

The [units policy](../tests/fixtures/example/leaderboards/units.yaml) allows changes to the estimator, seed, model name and segment definitions. Keep the reference fixed. Create a separate template for a variant. Inheritance shares recipe fields. Declare the model name, profile, tasks and leaderboard on the child itself.

The first reservation pins the board version. A changed reference requires a new version. Each eligible entry must reproduce the scoring fingerprint, selected folds, metric and direction. Exact ties share rank. Check `reason` on excluded entries. A validation preview checks the budget without reserving an attempt. A failed enabled attempt still counts. The time limit excludes over-budget results at completion.

Use `--agent` or `ML_AGENT` to distinguish competitors. The default is `local`. CLI `--leaderboard` or `--no-leaderboard` overrides task `log_to_leaderboard`, which overrides template `leaderboard.enabled`. A named board is required to opt in. Replays and adversarial diagnostics stay outside the competition. Tracking and leaderboard membership are separate settings.

### Findings and sync

Substitute the actual IDs in both the command and the JSON. The store calculates measured values from the cited runs. The author supplies the interpretation.

```sh
ml report CANDIDATE --stdin --json <<'JSON'
{
  "finding_id": "units-grid-review",
  "author": "search",
  "baseline_run_id": "BASELINE",
  "conclusion": "The validation winner increased test MAE.",
  "evidence": {"metric": "test/units_mae", "tables": ["folds"]}
}
JSON
ml findings units --include-failures --json
ml findings --run-id CANDIDATE --json
```

For a second writable copy of the same project, select the destination with `--project`. Supply a trusted source directory. Template scope brings in the baseline and the candidate in completion order. Repeating sync refreshes findings without creating another fit.

```sh
ml sync --project DESTINATION --from-project "$ML_PROJECT" --template example.search --json
ml db status --project DESTINATION --json
```

Local transfer supports completed runs. Failed attempts stay in the source store. A transferred retry retains its attempt number and counts prior failures against the agent’s budget. For individual imports, sync the referenced baseline before a finding that cites it.

### Optional tracking

Install the `wandb` extra and configure credentials in the publishing environment only when provider writes are intended. Enable publication in `mlproject.yaml` with this optional section.

```yaml
tracking:
  provider: wandb
  entity: your-team
  required: true
```

A result commits locally before publication. Required tracking reports an error when confirmation fails and excludes unconfirmed entries from local standings. Check `ml db status --json` for pending receipts. Retry with `ml publish RUN_ID --json` or add `--finding-id FINDING_ID` for a review. A disputed copy needs investigation. Keep the database and its adjacent `.tracking/` directory together.

Use `ml leaderboard units --source wandb --json` to verify provider copies against local evidence. Use `ml sync --run-id RUN_ID --json` to reconcile provider records already known locally. To import from a [trusted cloud profile](cloud.md), run `ml sync --profile remote --run-id RUN_ID --json` or discover runs with `ml sync --profile remote --template example.baseline --task train --json`.

## Agent workflows

Codex and Claude Code share the [same skill files](../skills/) through project-local links in `.agents/skills/` and `.claude/skills/`. For a new experiment, start with `ml-orient` and `ml-experiment`. For a question about past work, start with `ml-results` and use `ml-sync` when the requested records need refreshing. Use `ml-compare` and `ml-findings` for evidence, then `ml-report` to record an attributed conclusion.

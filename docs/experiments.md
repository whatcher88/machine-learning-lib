# Experiments and cross-validation

Follow the [nine-task walkthrough](task-examples.md) for an agent prompt, runnable CLI and Python examples, and the equivalent loops using Python objects.

Use `cross_validation` to measure how a recipe performs across independent fits. Each fit gets a fresh pipeline and trainer. The local task produces one run, one fold table and one summary. Use `train` separately to publish a reusable model.

## One question across several runs

Every managed run belongs to exactly one project experiment, including failed attempts and runs outside a leaderboard. A single `ml run` works without extra flags. It creates a stable experiment ID from the request ID and uses the task and template as a basic description. You can reuse the returned ID for more runs. An explicit ID is useful when an agent already knows the question it wants to answer.

For example, use the [writable fixture](../README.md#try-the-local-fixture) to compare the default estimator with a validation grid. The first reservation creates the experiment. Validation previews the definition and checks the limits without writing anything.

```sh
set -- example.search --experiment-id units-grid-01 --agent search \
  --hypothesis "Does varying C improve on the default?" \
  --experiment-label "Regularization grid" --max-runs 2 --max-seconds 3600
ml validate "$@" --task train --request-id grid-01-train --show-resolved --json
ml run "$@" --task train --request-id grid-01-train --json
ml validate "$@" --task validation_curves --request-id grid-01-curve --json
ml run "$@" --task validation_curves --request-id grid-01-curve --json
ml experiment units-grid-01 --json
ml runs --experiment-id units-grid-01 --status completed --json
```

The experiment has two runs. The curve run holds three points and six fold fits. A `tune` task would add one run with its own trials and folds. Use a fresh request ID for each new task or changed recipe. Repeating an unchanged request returns its stored outcome. An explicit `--retry-failed` creates a new run in the same experiment. A label is a searchable description and can repeat across experiments.

The first run pins the hypothesis, initiating agent, optional `--baseline-run-id` and limits. Supply a completed project run for an external baseline. Later tasks in the same store can supply just the experiment ID and their own run arguments. Other agents can contribute under their own names. The ID alone grants no leaderboard eligibility. Use `ml compare` for verified comparisons.

| Local limit | Effect |
|---|---|
| `--max-runs` | Caps attempts across all agents and tasks in this experiment. Failures and retries count |
| `--max-seconds` | Stops new reservations once this many seconds have elapsed since creation. Existing work can finish |
| `--max-test-runs` | Caps attempts configured to score the test set. Failed test attempts count. Validation-only tasks and drift diagnostics can still run |

All limits are optional positive integers. Leaderboard limits still apply separately. To keep test data out of the search, set `score_on: validation` for exploratory training and reserve a single test attempt with `--max-test-runs 1`. The current curve and tuning tasks each score their selected point on test, so each consumes one test attempt. Separate experiments share no test allowance.

Inspect the stored outcomes before closing the experiment. For the fixture above, the default has the lower test MAE. The following Python uses the two saved runs without fitting again.

```python
import machine_learning_lib as ml

study = ml.get_experiment("units-grid-01")
ids = {row["task"]: row["run_id"] for row in study["runs"]}
print(ml.compare_runs(baseline_run_id=ids["train"], run_id=ids["validation_curves"]))
ml.finish_experiment(
    study["experiment_id"],
    best_run_id=ids["train"],
    conclusion="The validation grid did not improve on the default.",
    next_experiment="Does changing the feature set help?",
)
```

Python accepts `ml.run(..., experiment_id="...", hypothesis="...")` and the equivalent keywords on `ml.validate` and `ml.submit`. Use `ml.list_experiments(status="open")` or `ml experiments --status open --json` to resume work. Experiment details include the most recent 50 runs by default. Use `--limit` up to 1,000 for a larger page. Counts include all stored runs.

Use `ml finish-experiment ID --conclusion "..." --best-run-id RUN_ID --json` to close an experiment, or `--status abandoned` to record why you stopped. A selected run must be a completed member. Closing blocks new local attempts and requires all local runs to have stopped. Repeating the same closure or retrieving an existing result is safe.

**Storage and sync.** The first write upgrades older DuckDB stores to schema 3. Reads use the same IDs before migration. Historical attempts sharing a request stay together. Reused labels alone never merge unrelated history. Stored plans and their hashes stay intact.

SageMaker carries the experiment ID in the staged plan and job handle. Until the first result is synced, supply the same definition on all related submissions. Wait for outstanding jobs and sync them before closing locally. Sync imports the definition and completed runs. The conclusion is written in the local project database. With tracking on, `ml finish-experiment` also [sends it to W&B](dashboard.md#what-is-saved-and-when), but sync does not import it into another project. Budget enforcement requires agents to share a local store, so capped experiments reject remote submission.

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

## Try CatBoost in one experiment

The [visits project](python.md#run-a-managed-experiment) trains CatBoost with validation-only scoring. Install the `catboost` and `optuna` extras. In a writable copy of `templates/visits.yaml`, append these entries under the existing `tasks` key, alongside `train` and `cross_validation`.

```yaml
  validation_curves:
    cv: cross_validation
    parameter: pipeline.estimator.parameters.depth
    values: [3, 4, 5]
  tune:
    cv: cross_validation
    trials: 3
    search:
      pipeline.estimator.parameters.depth: [3, 5]
      pipeline.estimator.parameters.learning_rate: [0.05, 0.08]
```

With `ML_PROJECT` set to that copy, run the three planned tasks. Each preview uses the same request ID as its corresponding run.

```python
import machine_learning_lib as ml

for task in ("train", "validation_curves", "tune"):
    options = dict(
        task=task,
        agent="search",
        experiment_id="try-catboost",
        hypothesis="How sensitive is CatBoost validation loss to depth and learning rate?",
        request_id=f"catboost-{task}",
        max_runs=3,
        max_test_runs=2,
    )
    plan = ml.validate("visits", **options)
    assert plan["backend"] == "local"
    result = ml.run("visits", **options)
    print(result.experiment_id, result.run_id, result.selected_point)

print(ml.get_experiment("try-catboost")["runs"])
```

Expect three runs and 13 fits. Training fits once. The curve and tuning runs each fit three candidates on two folds and score only their chosen candidate on test. Compare validation scores on matching folds. The training run uses a different validation window. Choosing a configuration for a reusable model requires another `train` request with those settings, so allow a fourth attempt at the outset if you plan to train it.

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

A leaderboard file lives in one of two places. A model folder can hold its own `leaderboard.yaml`. Then every config of that folder is on it, with no line of its own, and `ml leaderboard --project FOLDER` needs no name. A config can still say `leaderboard: {enabled: false}` to stay out of the ranking. Without that file, a config names a file of the shared `leaderboards` folder with `leaderboard: {name: units}`, as the example project does. Moving a file from the shared folder to the model folder keeps its name, its version and its entries.

By default, everything outside `vary` must match the reference. Set `compare: test_rows` instead to rank models that were trained on different data or with different inputs. Then only the test must match: the project, the problem, the scored rows, their answers and the measures. Leave `vary` out, because everything else may already change. The scored rows match when their keys, order, answers and context columns are equal, including the column types, so prepare every dataset from the same file of test rows. A file can also say itself what every entry is scored on: see [a file with a `metrics` block](#a-file-with-a-metrics-block).

Three more fields help to read a ranking. They never change a score or a place, so you can edit them without a new version:

```yaml
checks:  # What a run must also meet. Give min, max or both. The limits themselves pass.
  total_vs_sales: {min: -0.10, max: 0.10}
tie_within: 0.01  # Within 1% of the best run that passes every check, two runs are tied.
notes: The simplest model wins a tie.  # Anything that a reader needs to know.
```

`ml leaderboard` adds `failed_checks` and `tied_for_first` to each ranked run, and the three fields under `rules`. A run keeps its place when it fails a check. Each run also has the status, the question and the conclusion of its experiment.

A run loses its place when its experiment is closed with `--status abandoned`. Use it for a mistake, such as wrong training rows. An idea that did not work is a result, so close it as completed.

The first reservation pins the board version. A changed reference requires a new version. Each eligible entry must reproduce the scoring fingerprint, selected folds, metric and direction. Exact ties share rank. Check `reason` on excluded entries. A validation preview checks the budget without reserving an attempt. A failed enabled attempt still counts. The time limit excludes over-budget results at completion.

Use `--agent` or `ML_AGENT` to distinguish competitors. The default is `local`. CLI `--leaderboard` or `--no-leaderboard` overrides task `log_to_leaderboard`, which overrides template `leaderboard.enabled`. A named board is required to opt in. Replays and adversarial diagnostics stay outside the competition. Tracking and leaderboard membership are separate settings.

#### A file with a `metrics` block

A `metrics` block makes the leaderboard file say how every config on it is measured. A file without the block works as described above. This made-up file ranks forecasts of the units that a small shop sells:

```yaml
name: units
version: 1
reference: production  # The config that the others are compared with.
dataset:  # The one table that every entry is scored on.
  source:
    uri: data/scored_rows.parquet  # A Parquet file, relative to the model folder, or in S3.
    test: part == 'test'
    validation: part == 'validation'
  key: [row_id]
  label: {definition: units, dtype: float}  # The answer is one column.
metrics:
  where: stock > 0  # Only these rows count.
  primary: rmse  # Ranks the entries.
  tie_break: [mae]  # Orders entries with the same primary score.
  auxiliary: [bias, wape]  # Shown. They never rank.
segments:  # Named parts of the rows. Every run scores them.
  low_stock: stock <= 2
  empty_shelf: stock <= 0  # `where` leaves these rows out of the ranking.
gates:  # The values that pass, the limits included. Give min, max or both.
  - {metric: bias, min: -0.10, max: 0.10}
  - {metric: bias, segment: low_stock, min: -0.25, max: 0.25}
tie_within: 0.01
notes: The simplest model wins a tie.
```

The file has no `compare`, `vary` or `checks`, and one that mixes them with a `metrics` block is refused. `budget` works as in any leaderboard file.

**The rows.** Leave `key`, `label` and the `test` and `validation` conditions out when the source is a Parquet file of rows from [`ml task prepare`](../README.md#prepare-a-dataset-once-and-train-several-configs): the one that it saved in S3, or an export of its rows. The columns of that file give them. A project without a SageMaker profile keeps its prepared rows in `dataset.duckdb`, which a leaderboard cannot name, so export them to Parquet first. For any other Parquet file, write `key`, `label` and `test`. A key matches only values of the same type, so store it as text in both files or as numbers in both. The `validation` condition is needed only by runs that score validation. The key must be unique, and every scored row needs an answer. A condition compares columns with `==`, `!=`, `<`, `<=`, `>`, `>=`, `in` or `not in`, finds missing values with `is None` and `is not None`, and joins comparisons with `and`, `or` and `not`. A true or false column alone is also a condition.

**The metrics.** Use metrics that read the prediction and the answer. Evaluators and metrics that read a context column are refused. The primary and the tie-breaks need a better side. `bias` is the total forecast divided by the total answer, minus one. It has no better side, so put it in `auxiliary` and limit it with a gate. `wape` is the sum of the absolute errors divided by the total answer, and lower is better. Both are undefined when the answer adds up to zero or less. A run is refused before any fit when `where` leaves none of its scored rows, or when a metric that compares numbers, such as `rmse`, meets a `bool` answer.

**The configs.** They leave out `evaluation`, `trainer.strategy` and `dataset.scoring_weight_column`, in the config and in every parent. Otherwise the command stops and names the leaderboard. A positive class other than 1 is refused too. This also holds for a config with `leaderboard: {enabled: false}`. Each run saves its predictions and the training history that the estimator gives, whatever the `outputs` of the config say.

**The entries.** Each one is scored on the rows of `dataset`, in the order of their key. So entries compare whatever their training data, inputs or estimator, as long as they have the same `problem`. When the leaderboard uses a metric of the project's own code, they also need the same version of that code. The test rows of a config must be exactly those of the leaderboard, by key. Otherwise the run is refused with both counts. A run with `score_on: validation` gets the same metrics on the validation rows and no place in the ranking, so asking for one with `--leaderboard` or `log_to_leaderboard: true` is refused. Its validation rows must be exactly those of the leaderboard too. In cross-validation and the search tasks, the validation scores of the folds use all their rows, not only those of `where`.

**Gates.** `ml leaderboard` adds `metrics`, with the role of each name, and shows the gates under `rules.gates`. Each ranked entry has `failed_gates`, with the `metric`, `value`, `min` and `max` of each gate that it fails. With `tie_within`, it also has `tied_for_first`, read as above with gates in place of checks. A failed gate only marks an entry. The entry keeps its place, and nothing turns a gate off for one entry.

**Segments.** A segment is a name and a condition. It holds all the rows of the scored partition (test or validation) that meet the condition, whatever `metrics.where` says. Segments can overlap. A condition that does not fit the columns is refused before any fit.

Every run of the leaderboard that scores its rows also scores the segments, in the same job. The run saves them as its `segments` table: the group `all` holds the rows that count, and each segment is a group of the dimension `segment`. Each group has `rows`, `actual`, `predicted` and every metric. `actual` and `predicted` are the sums of the answer and of the forecast, or of the probability of a binary model. A run with folds saves the mean of the folds. If the segments cannot be scored, or fail in one of the folds, the run warns, keeps its metrics and has no `segments` table.

Each ranked entry of `ml leaderboard` has a `name` (its config), a `kind` (`saved forecast` for the estimator `finished_forecast`, `model` for any other) and, when the file has segments, `segments`: `scored` or `not scored yet`.

A gate with a `segment` is read from the saved scores. An entry that fails it has the gate, with its `segment`, in `failed_gates`. It keeps its place and is left out of the tie. A gate also fails when its value is undefined, as `bias` is on a segment without rows. An entry that is `not scored yet` fails no gate on a segment. Run `ml segments` to score it.

##### Read the scores by segment

`ml segments` answers two questions. The first is how the ranked entries compare in each segment, for one metric: the primary one, or `--metric`. Before any run of the version that the file has today, the command stops with `No run of units version 1 yet. Run a config to get one`.

```sh
ml segments --project FOLDER --metric rmse --json
```

This made-up answer is shortened. It shows two entries, one segment, and an entry that could not be scored:

```json
{"metric": "rmse", "direction": "min",
 "not_scored": [
  {"run_id": "RUN_C", "name": "older", "reason": "the run saved no predictions"}],
 "entries": [
  {"rank": 1, "run_id": "RUN_A", "name": "simple", "kind": "saved forecast",
   "all": {"value": 1.095, "rows": 5, "best": true, "tied": false},
   "segments": {"empty_shelf": {"value": 7.0, "rows": 1, "best": false, "tied": false}}},
  {"rank": 2, "run_id": "RUN_B", "name": "production", "kind": "saved forecast",
   "all": {"value": 1.265, "rows": 5, "best": false, "tied": false},
   "segments": {"empty_shelf": {"value": 0.0, "rows": 1, "best": true, "tied": false}}}]}
```

A column is `all` (the rows that count) or one segment. `best` marks the best value of a column by the direction of the metric. `tied` marks the others within `tie_within` of it, or equal to it without `tie_within`. The marks do not look at gates. A metric without a direction, such as `bias`, marks nothing.

The second question is what one entry measured everywhere. This answer is shortened too, to one segment:

```sh
ml segments --project FOLDER --entry simple --json
```

```json
{"metrics": ["rmse", "mae", "bias", "wape"], "not_scored": [],
 "entries": [
  {"rank": 1, "run_id": "RUN_A", "name": "simple", "kind": "saved forecast",
   "all": {"rows": 5, "actual": 20.0, "predicted": 16.0,
           "metrics": {"rmse": 1.095, "mae": 0.8, "bias": -0.2, "wape": 0.2}},
   "segments": {"empty_shelf": {"rows": 1, "actual": 2.0, "predicted": 9.0,
                                "metrics": {"rmse": 7.0, "mae": 7.0, "bias": 3.5, "wape": 3.5}}}}]}
```

Name an entry by its run ID, or by its config name, which means the best ranked run of that config. Repeat `--entry` to open more. An opened entry has every metric, so `--metric` together with `--entry` is refused. For a file in the shared `leaderboards` folder, add its name: `ml segments units`.

**When the file changes.** Before it answers, `ml segments` scores every ranked entry that has no scores for the segments that the file has today. It uses the saved predictions, so nothing trains and no run changes. The new scores are saved beside the runs, and with [tracking](#optional-tracking) on they are sent to W&B. An entry that cannot be scored is listed in `not_scored` with the reason:

- The condition of a segment does not fit the columns of the rows, or the file of the rows cannot be read. After an edit of the file, look here first: it is the reason of every entry that waits to be scored.
- The leaderboard lists a metric of the project's own code. Such a leaderboard is scored by segment only in a run.
- The run saved no predictions.
- The run is of another version of the leaderboard.
- The rows of the dataset changed since the run. The keys differ, or the metrics on the rows that count no longer match those of the run.
- The run has folds and a metric that selects a threshold, such as `recall_at_1pct_fpr`.
- With `--metric`: `the run did not measure <metric>`, when the file got a metric without a new version. The entries that ran before it did not measure it.

The rows of a version are not meant to change, and a change is not always detected. Saved scores are reused while the segments stay the same. A changed value in a column that only a segment reads is not seen. Neither is a changed answer on a row that `metrics.where` leaves out. Give a changed dataset a new version.

You can edit `segments`, `gates`, `tie_within` and `notes` without a new version. After a change of `segments`, a run that is repeated with the same `--request-id` is refused (`Conflicting body for an existing request ID`, or on SageMaker `Conflicting plan for this request ID`), so use a new request ID. Raise the version when you change `dataset` or `metrics`. A saved run can be scored again with `--task evaluate --source-run-id RUN_ID`, without a segments file, because the leaderboard sets the segments. On SageMaker, see [what a job reads](cloud.md#contracts-between-the-adapters).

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
  project: your-project  # Optional. Defaults to this project's own name.
  required: true
```

Every `ml run` then appears in W&B by itself. The run opens as `running` before the fit, and the same run is completed with its scores or marked as failed. A SageMaker job does this from inside the job when [`tracking.secret_arn`](cloud.md) is set. Without it, `ml sync` sends the run. A W&B problem never stops a fit. The run is saved locally, and a warning names the command that sends it later.

The [scores by segment](#read-the-scores-by-segment) of a run are sent as a W&B run of their own, with the job type `segments`. It holds the ID of the run, the definition of the segments and the scores. The scores are sent when they are saved: with their run, when a run is imported, and when `ml segments` scores it. A SageMaker job sends only its run. The scores by segment are sent when the run is imported.

Several projects can share one W&B project. Each run and finding is tagged with its leaderboard, so filter by that tag to get one table per leaderboard.

The local database keeps everything. W&B receives a copy of the results: metrics, headline score, leaderboard and ranking fields, hypothesis, attribution, times and fingerprints. A finding is published with its conclusion and evidence, and a closed experiment with its conclusion.

Each run also shows the details that explain its score:

| Detail | Where in W&B | When it is there |
|---|---|---|
| Settings: estimator, preprocessing, features, trainer, metrics with their direction, and task options | `settings` in the run's config, from the start | Always |
| Training curves | Charts named `curves/...`, by iteration | `training_history` is an output |
| Feature importance | `feature_importance` table and a chart of the top 20 | `feature_importance` is an output |
| Fold scores | `folds` table | Cross-validation and the search tasks |
| What the task found: each value tried, trial, training size or feature set | `results/...` tables | Search tasks and adversarial validation |

Settings and importance include column names. The details are for reading: they are not part of the verified record and never affect a ranking. If one cannot be sent, a warning names the run and its scores are still published. Curves are sent when the fit ends. Values under common credential names, such as `token` and `password`, are removed from the settings. Predictions, models, file addresses, machine settings and error text stay local. W&B itself adds the temporary path of each uploaded table or finding, which can show the computer's username.

A result commits locally before publication. Required tracking reports an error when confirmation fails and excludes unconfirmed entries from local standings. Check `ml db status --json` for pending receipts. Retry with `ml publish RUN_ID --json` or add `--finding-id FINDING_ID` for a review. Use `ml publish --experiment-id ID --json` for a conclusion. `ml publish RUN_ID` also sends the scores by segment of the run, and there is no command to retry them alone. It answers with the receipt of the run and, when the run has scores by segment, their receipts under `segments`. A pending receipt of scores by segment has `source_run_id`, which is the ID to give, and `definition`. Scores by segment that were saved and never sent are in `never_sent` under `segments`, with their `run_id` and `definition`. W&B can take about a minute to show a finished run, so a first publication usually returns `pending`. Reading `ml leaderboard units --source wandb` later confirms it. That read checks runs only. Pending scores by segment are confirmed by `ml sync --run-id RUN_ID` (or `--template NAME`) or by `ml publish RUN_ID`. With `required: true` that delay is an error, although the run is saved. Required tracking looks at the run only, so scores by segment that are not confirmed stop no command. A disputed copy needs investigation. One case is expected. When two computers each score the same run again for the same segments, their numbers can differ in the last digits. W&B keeps the first scores, and the second computer gets a receipt that is `disputed` and stays so. The page is right. Keep the database and its adjacent `.tracking/` directory together.

Use `ml leaderboard units --source wandb --json` to verify provider copies against local evidence. Use `ml sync --run-id RUN_ID --json` to reconcile provider records already known locally. It only checks what W&B has, and its row has `segments` when the run has scores by segment. To import from a [trusted cloud profile](cloud.md), run `ml sync --profile remote --run-id RUN_ID --json` or discover runs with `ml sync --profile remote --template example.baseline --task train --json`.

### See the runs in one page

`ml dashboard --open` reads the runs back from W&B and builds a leaderboard page that opens in the browser. [How the dashboard works](dashboard.md) explains the page, what is saved in W&B and when.

## Agent workflows

Codex and Claude Code share the [same skill files](../skills/) through project-local links in `.agents/skills/` and `.claude/skills/`. For a new experiment, start with `ml-orient` and `ml-experiment`. For a question about past work, start with `ml-results` and use `ml-sync` when the requested records need refreshing. Use `ml-compare` and `ml-findings` for evidence, then `ml-report` to record an attributed conclusion. Use `ml-dashboard` to rebuild the W&B page and check that nothing is missing.

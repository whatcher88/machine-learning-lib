# The leaderboard file, its metrics, segments and gates

Design for review · 31 December 2026 · Status: waiting for William's approval · Nothing is built

Three pages hold the whole design. Each subject has one home, and the others only point to it.

| Subject | Its home |
|---|---|
| The leaderboard file, the metrics, the segments, the gates and the views | The Claude doc [Scores by segment in the leaderboard](https://claude.ai/artifact/FBQr9FSJDUqWAJBAiA9o4v). This file is the same design for the builder. Where the two differ, the Claude doc wins |
| Packages, the join, `ml package`, `ml evaluate` and releases | [One package for all the models of a forecast](https://claude.ai/artifact/PnzkvPM89PhzHbyofJcHgc) |
| The mini projects, the rules that the two designs share, the order of the work and PC Factory | [One mini project per model](https://claude.ai/artifact/KtGk7rHFZB8nqrYKb9v5PQ), section "Where the two designs must agree" |

## Intent

A leaderboard is the evaluation. One file per model folder says which data every entry is
scored on, which metrics are measured, which parts of the data to look at, and what an entry
must pass to be chosen. A model config says how a model is made and nothing about how it is
measured. William wants to open one entry and see its metrics by segment, and to read the whole
leaderboard by segment for one metric, to see if an entry is better in all the segments or not.

- **Goals.** One file with separate blocks: `budget`, `dataset`, `metrics`, `segments`, `gates`,
  `notes`. The metrics have roles: primary, tie-break, auxiliary. A segment is a name and a
  condition. One scoring for every kind of entry. Two views by segment.
- **Non-goals.** Splitting a column into one segment per value. Metrics that are not a plain
  name on some rows (another count of the sales, sums over groups of rows). Packages and
  `ml evaluate`, which are the package design. Any change to how a model trains.
- **Anti-goals.** A second place that says how something is measured. A change to a finished
  run. A change under `pipeline/` or `artifacts/`. A file written the old way that stops
  loading or changes its numbers.

## Approaches

| Choice | Picked | Rejected, and why |
|---|---|---|
| Where the evaluation is written | Only in the leaderboard file of the folder | In each model config: the configs of a folder must be kept equal and the leaderboard does not say what it measures |
| What a segment is | A name and a condition | A column split by value: `familia_id` alone is 152 evaluations. A metric name per part, as `total_vs_sales_restocked`: 20 names for 3 measures |
| The data of a leaderboard | One `dataset` block, written as in a model config | A separate key for test rows: a second word for the same thing, and no place for the validation rows |
| When segments are scored | In the scoring of the entry, and again from its saved table when `segments` changes | Only inside the run: a new segment would need every entry made again |
| Where segment results are saved | Additive tables in the result store and a W&B record of their own | Inside the run: a finished run is sealed by its summary and receipt |

## Constraints

- A finished run never changes: no new artifact, no new metric, no change to its summary.
- Files written the old way keep loading and give the same numbers and the same keys.
- The scoring starts from a table of predictions by row key. It must not ask how the table was
  made, and it must not need a model config or `tasks.train.outputs.predictions`.
- Nothing under `pipeline/` or `artifacts/` changes.
- A leaderboard dataset can have millions of test rows, and it is scored on a laptop. Read only
  the columns that the conditions name, one partition at a time, and keep nothing between
  entries but those columns.

## The leaderboard file

```yaml
# final_forecast/leaderboard.yaml
name: forecast
version: 4
reference: production

budget:
  backend: any
  seconds_per_run: 1800

dataset:
  source:
    uri: s3://bucket/forecast/datasets/leaderboard_2026/rows.parquet
    test: partition == 'test'
    validation: partition == 'validation'

metrics:
  where: store_stock > 0 and familia_id != 1343
  primary: rmse
  tie_break: []
  auxiliary: [bias, wape]

segments:
  restocked: store_stock <= 0 and in_transit <= 0 and sold_56d > 0 and next_days_with_stock >= 10
  price_change: main and precio_dias_antiguedad < 7

gates:
  - {metric: bias, min: -0.10, max: 0.10}
  - {metric: bias, segment: restocked, min: -0.20, max: 0.20}
tie_within: 0.01

notes: |
  ...
```

- **Where it lives.** `<model folder>/leaderboard.yaml`. Every config of the folder is on it,
  with no line of its own, also a config that extends another. `leaderboard: {enabled: false}`
  in a config still keeps a trial out of the ranking. Commands need only `--project`. A project
  without that file keeps the lookup of today: `<leaderboards folder>/<name>.yaml`, named by the
  config's `leaderboard.name`.
- **Two shapes of file.** A file with a `metrics` block is the new shape. A file without one is
  the shape of today (`checks`, `compare`, `vary`) and is read by `LeaderboardSpec` unchanged. A
  file with keys of both shapes is refused, naming them.
- **`dataset`** takes the keys of a model config's `dataset` that say where the rows are and what
  they are: `source` with `uri`, `test` and `validation`, and the key and the label when the
  rows are not a prepared snapshot. It has no `features` and no `context`. Left out, `test` and
  `validation` are the partitions that the snapshot itself assigns.
- **Only this block names data.** The scoring reads the row key, the answer and the columns
  of the conditions. The other columns of the table are inputs of models. A package, or a
  model of another folder, forecasts on this table with `ml evaluate`, so the table holds the
  inputs it needs. There is no second table: not in this file, not in a package and not in
  a flag of a command. An entry made with `ml run` keeps the dataset of its own config, as
  today. The leaderboard reads the answer and the conditions from its own table and checks
  that the entry has exactly its row keys.
- **A run that goes to SageMaker takes its leaderboard with it.** The plan is written to the
  job's folder as `plan.json` today, with the name, the version and the frozen rules of the
  leaderboard. In the new shape it also carries the metrics and the address of the dataset.
- **`metrics.where`, the `test` and `validation` conditions and each segment** are conditions in
  the language of `data/expressions.py`, checked against the columns of the dataset when the
  file is read. A true or false column alone is a valid condition.
- **`metrics.primary`** is one name with a direction. `tie_break` and `auxiliary` are lists of
  names. A metric with no direction, such as `bias`, cannot be primary or tie-break.
- **`gates`** entries name a `metric` of the file and, optionally, a `segment` of the file. They
  need `min`, `max` or both.
- **No `compare` and no `vary`.** In the new shape every entry is scored on the leaderboard's own
  dataset, so entries are comparable whatever made them. Comparing by recipe only exists in
  files of the old shape.

## What a version fixes

`dataset` and `metrics` are fixed with the version. `segments`, `gates`, `tie_within` and `notes`
are how to read the ranking and can change at any time.

The comparison key of a board of the new shape comes from the file and its dataset, never from
a config. It covers the project name, the leaderboard name and version, the `problem` of the
entry, the `metrics` block, the
definition and version of each metric, and the fingerprint of the scored rows: their keys, their
answer and the columns that `metrics.where` reads. `reference` only names the entry to beat. So
an entry with no config, such as a package, can match the board.

## Entries, and the one scoring

An entry is one line of a leaderboard: a model trained in the folder, a saved forecast, a
package, or one model of another folder. Each gives one predictions table, indexed by the row
key of the dataset, with the columns that the metrics read (`value` for a forecast).

There is one scoring entry point, and every task that makes an entry calls it:

```python
# machine_learning_lib/evaluation/entry.py
def score_entry(board, rows, predictions, *, registry) -> EntryScores: ...
```

- `board` is the parsed file. `rows` are the rows of one partition of its dataset, test or
  validation, with the answer and the columns of the conditions. `predictions` is the table of
  the entry.
- It refuses a table whose keys are not exactly the keys of `rows`, with the two counts.
- It returns the metrics on the rows of `metrics.where`, and for each segment its rows, the sum
  of the answer, the sum of `value` and every metric. It reads and writes nothing.
- `TaskContext.evaluate` calls it when the folder's board has the new shape, and the task
  returns that report as today. So the train task, the replay and the package design's
  `ml evaluate` are saved, ranked and published by the same code, and `ml evaluate` adds no
  scoring of its own.
- Scored on the validation rows, an entry gets the same metrics and segments under the split
  `validation`. It is never reserved in the ranking.
- A run of a leaderboard always saves, whatever its `outputs` say: the predictions table of the
  scored partition, because the segments are scored again from it, and the training history when
  the estimator gives one. The owner asked that the training metrics, the evaluation metrics and
  the segments of every run are saved, and that what is evaluated comes from the leaderboard
  alone.
- An entry carries its name and its kind in its plan: the config name, the package name, or
  `<folder>/<run>`, and `model`, `saved forecast` or `package`. The ranking, `ml segments` and
  the page use that name. The package design adds the models and the join of a package.

The package session builds `ml evaluate` after step 2 below is merged, on this entry point.

## Model configs

Under a board of the new shape, a config must not have `evaluation`, `trainer.strategy` or
`dataset.context` columns for metrics. The command stops and says that the leaderboard sets
them. The plan takes its objective, its direction, its tie-breaks and its metric list from the
board, so validation selection, cross-validation and the W&B summary work as today.
`trainer.strategy` stays required for a config that is on no board of the new shape.

## The metrics

- `bias`: the sum of `value` over the sum of the answer, minus 1. No direction. For a binary
  model it reads `probability`: the chances added up over the rows that sold, minus 1.
- `wape`: the sum of the absolute errors over the sum of the answer. Lower is better.
- Both are undefined, with a reason, when the rows are empty or the answer adds up to zero.
- `unit_forecast` and its 20 names stay for files of the old shape. Five of them have no new
  form: the three against `without_large_orders`, `company_error_share` and `weekly_miss`.

## Segments

- A segment is exactly the rows of its condition, within the scored partition. It does not add
  to `metrics.where`.
- The segments are scored in the job, by `score_entry`, right after the metrics. So a job in
  SageMaker scores them in the cloud. They are saved with the run as its `segments` table, and
  the same rows are written to the tables below when the run is saved.
- When `segments` changes in the file, `ml segments` scores the saved predictions again, for the
  new definition. Nothing trains, and the finished run does not change.
- The definition digest is `digest({format: 2, segments, rows fingerprint})`. A saved report is
  reused while its digest is the current one.
- `results/_segments.py` creates two tables on first write, in the way of the ranking ledger:
  `segment_reports(run_id, definition, leaderboard, version, split, status, reason, rules JSON,
  created_at)` and `segment_scores(run_id, definition, segment, rows, actual, predicted, metric,
  value, status, reason)`. A failure is saved too, with its reason, and tried again later.
- A problem in the segments never loses a run: it becomes a warning and a saved failure.

## Gates and ties

- A gate on the rows that count reads the saved metric of the run. A gate on a segment reads the
  saved report of the current definition. Without that report the gate shows "not scored yet",
  and `ml segments` fills it.
- A run is saved and registered whether it passes the gates or not. An entry that fails a gate
  is registered as failed: it keeps its place, marked, and cannot be chosen. The ranking says
  why, for each failed gate: the metric, the segment if any, the value of the entry and the
  limit. A tie is measured from the best entry that passes every gate, as `rules.judge` does
  with `checks` today.
- There is no way to pass over a gate. The limits are how to read a ranking and can change at
  any time, which is enough.
- The tie-break orders entries with exactly the same primary, as today.

## Commands and views

- `ml segments --project P`: the leaderboard by segment. One line per eligible entry, one column
  for the rows that count and one per segment, for one metric: the primary, or `--metric M`. The
  best of each column is marked, and entries within `tie_within` of it are marked too.
- `ml segments --project P --entry NAME [--entry NAME]...`: one entry opened, or several side by
  side. Every metric in every segment, with rows, the sum of the answer and the sum of `value`.
- Before answering, the command scores the segments of every eligible entry that has no saved
  report for the current definition, from its saved predictions table. Nothing trains.
- `ml leaderboard` shows the metrics in the order primary, tie-break, auxiliary, the kind of
  each entry and a gates column.
- `ml dashboard --project P` writes the page in the folder, so the pages of several folders do
  not overwrite each other. The page has the same three views.
- A report is its own W&B record, as a finding is: job type `segments`, with the run, the
  definition and the scores inside the verified record. No W&B table is sent.

## Steps

Each step is one pull request to `main` with its tests. They are steps 1 to 3 of the plan page.

1. **The file in its folder.** `leaderboard.yaml` in a model folder, every config of the folder
   on it, commands with only `--project`, the page written in the folder, the shared folder
   still loading. Done when a test project with two folders ranks each one in its own
   leaderboard and page.
2. **The blocks and the scoring.** `dataset`, `metrics`, `gates`, the entry point `score_entry`,
   `bias` and `wape`, configs without evaluation, the comparison key from the file. Done when
   files of the old shape give the same numbers and keys as before, and the three entries of
   the Claude doc give, with the new names, the rmse and the bias that the doc shows for them.
   A scoring on the validation rows gets the same metrics and does not rank.
3. **The segments and the views.** `segments`, the tables, `ml segments`, the gates on a
   segment, the W&B record, the page and the guides. Done when the segments of the Claude doc
   give the numbers of its Segments table.

## To check when planning

- How a plan of the new shape reaches a SageMaker worker. The worker needs the new library in
  its image, because an older one cannot read the board.
- Whether the frozen reference of a board of the new shape can live in `ranking_boards` without
  a new store version, so that an older checkout still opens the same `training.duckdb`.
- That making `trainer.strategy` optional changes no fingerprint of a config of the old shape.
- How one metric name, `bias`, reads `value` or `probability` in the metric registry.
- The time and the memory to score the segments of every entry of `forecast` on the Mac.

## Left to the builder

Names of private helpers. The exact JSON of `ml segments`. The layout and the styles of the
page parts, in the style of the existing tables.

## Asked of PC Factory, not part of this work

One table for each leaderboard: the row key, the answer, the columns of the conditions, and the
rows of the test and of the validation, and the inputs of the models that enter with
`ml evaluate`. The dates of the test and of the validation, the dates that stay reserved, the
steps and the reruns are in the plan page.

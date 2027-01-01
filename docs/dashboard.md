# How the dashboard works

W&B is the database. `ml dashboard` reads it and builds one HTML page that you open in the browser.

```text
ml run, ml report, ml finish-experiment  ->  local database  ->  W&B  ->  ml dashboard  ->  dashboard.html
```

```sh
ml dashboard --open
ml dashboard --wandb your-team/your-project --output board.html  # Without an mlproject.yaml.
```

There is no server. The page is a single file that works offline. It is a snapshot, so run the command again to see new runs.

## What is saved and when

Only the scores are automatic. A person or an agent writes the rest after looking at the results.

| What | Example | Command | When it reaches W&B |
|---|---|---|---|
| Run: metrics, settings, times | Log loss 0.413 | `ml run` | Automatically, when the run starts and ends |
| Task output: tables behind the charts | Log loss at depth 4, 6 and 8 | `ml run` | Automatically, with the run |
| Scores by segment: one run on each [segment](experiments.md#read-the-scores-by-segment) | `bias` is 3.5 on `empty_shelf` | `ml run`, `ml segments` | Automatically: with the run, when a run is imported, and when `ml segments` scores it |
| Finding: what one run shows | "Depth 4 was worse on both machines" | `ml report RUN_ID` | When someone writes it |
| Conclusion: the decision about the whole experiment | "Keep depth 8" | `ml finish-experiment ID` | When someone closes the experiment |

An experiment groups runs that answer one question. It stays open until someone closes it, which can be days after its last run:

```sh
ml run example.search --experiment-id units-grid --hypothesis "Does more regularization help?"
ml run example.search --task validation_curves --experiment-id units-grid
# Review the runs, then decide.
ml finish-experiment units-grid --conclusion "Keep the default." --best-run-id RUN_ID --next-experiment "Do more rows help?"
```

A finding can be corrected by a later one. A conclusion is final: to revisit the question, start another experiment.

If W&B was not available, everything is still in the local database. Send it later. Repeating a command never makes a second copy.

```sh
ml publish RUN_ID
ml publish RUN_ID --finding-id FINDING_ID
ml publish --experiment-id EXPERIMENT_ID
```

Runs, findings and conclusions from before tracking was turned on are sent with the same commands. To find them, run `ml db status --json`. `never_sent` lists their IDs, and `pending_publications` lists the ones that W&B has not confirmed. `ml publish RUN_ID` also sends the scores by segment of the run.

## How it is stored in W&B

Everything is a W&B run. Its job type says what it holds:

| Job type | Holds |
|---|---|
| The task, such as `train` or `validation_curves` | One of our runs |
| `report` | One finding, linked to its run by `source_run_id` |
| `experiment` | One conclusion, linked to its runs by the experiment ID |
| `segments` | The scores by segment of one run under one definition of the segments, linked to its run by `source_run_id`. No tables |

Inside a run, the page uses three parts:

- **`record`, in the config:** the metrics, ranking fields, hypothesis and text, with a fingerprint. This is the part that the ranking trusts.
- **`settings`, in the config:** the model, features and training options.
- **Tables and history:** `curves/...`, `feature_importance`, `folds` and `results/...`. They are only for reading.

A `segments` run keeps its record under `segments` in the config, not under `record`. A library from before these runs reads only `record`, so it does not list them as runs. It leaves them out and counts them in `other_runs`.

Each task has its own result table:

| Task | Table | One row per |
|---|---|---|
| `validation_curves` | `results/curve` | Value of the parameter |
| `learning_curves`, `time_learning_curves` | `results/curve` | Share of the training rows, or days of data |
| `tune` | `results/trials` | Trial |
| `feature_selection` | `results/selection` | Set of features |
| `adversarial_validation` | `results/diagnostics`, `results/drift` | Fold, and feature |

The search tables hold scores on the validation rows. Scores on the training rows are not saved, so these charts cannot show overfitting.

## Use it in another project

Nothing in the page is written for one project. Names, metrics and models come from the runs, so any project of this library can use it. Turn tracking on in its `mlproject.yaml`, train a model, then run `ml dashboard --open`:

```yaml
tracking:
  provider: wandb
  entity: your-team
  project: your-project
```

- **A new leaderboard** gets its own tab, for any kind of model that the library can train.
- **A metric of your own** gets a column and a chart. Each run says if lower or higher is better.
- **A big project** stays readable. Tables open with 20 rows and, when there are more than five metrics, with four of them. A button shows the rest.

It reads only runs that this library sent. It counts the other runs in the W&B project and leaves them out. Results without test scores and rankings, such as clusters or generated text, have no charts here.

## How the page is built

1. **Read.** The [reader](../src/machine_learning_lib/dashboard/reader.py) uses the W&B API to list every run in the project, then downloads its tables and training curves.
2. **Check.** Each record must still match its fingerprint. A record that was changed in W&B is listed with the reason, but gets no rank. Changed scores by segment are not used.
3. **Group.** [boards.py](../src/machine_learning_lib/dashboard/boards.py) makes one leaderboard per name and rules version, and ranks it like `ml leaderboard`. It joins findings and scores by segment to their run, and conclusions to their experiment.
4. **Write.** [page.py](../src/machine_learning_lib/dashboard/page.py) puts the data, style and code in one file.

Reading W&B needs the `wandb` extra and its usual credentials. They are used only in the first step and are never in the page. The command changes nothing in W&B or in the local results.

By default it reads the W&B project in `mlproject.yaml` and writes `dashboard.html` next to the results database. Several models can share one W&B project and one page. When the settings name no W&B project, each model folder has its own, and its page is written in that folder. The page also reads the `leaderboard.yaml` of each model folder.

## What each page shows

The top menu has three pages. Each one has a tab per model, such as `sale` (binary) or `units` (regression), and changing page keeps the model.

- **Leaderboard:** the ranking table first, then a chart per metric. The table has every run of that model and every task. Sort it by rank, by when each run completed or by another metric, and filter it by task. If the [rules file](experiments.md#competition-rules) has checks, a tie or notes, the table shows them. The runs of an abandoned experiment are hidden behind a button. If the rules changed, a link opens the older version, because its scores are not comparable.
- **Experiments:** one row per question, with its status, runs and best score. Filter it by open or concluded. Open one to see the chart and scores of each run, its findings and its conclusion.
- **Logbook:** what was learned and decided, newest first, for one model or for all of them. An experiment appears here once it has a finding or a conclusion.

Runs with equal scores share a rank in `ml leaderboard`. The page lists them as 1, 2, 3, with the one that finished first on top.

A [leaderboard file with a `metrics` block](experiments.md#a-file-with-a-metrics-block) and `segments` adds more to the runs of its version:

- **By segment**, on the leaderboard page: one metric at a time and one line per ranked run that has these scores, with a column for the rows that count and one per segment. Each column has its `Best` and `Tied` marks, as in `ml segments`. A metric without a direction, such as `bias`, marks nothing. The other ranked runs are named under the table.
- **Scores by segment**, on the page of a ranked run and in a comparison: every metric in every segment, with the rows, the sum of the answer and the sum of the forecast, as `ml segments --entry` gives them.
- **Gates on a segment:** the ranking checks them as `ml leaderboard` does. A run that fails one is named under `Checks` and is left out of the tie.

A ranked run is `not scored yet` when W&B has no verified scores of it for the segments that the file has today. It then fails no gate on a segment. `ml segments` scores the ranked runs that have no scores, and sends them when tracking is on. `ml publish RUN_ID` sends scores that were saved while tracking was off, or that W&B did not confirm. Then build the page again. The page reads only W&B and the leaderboard files, never the local results. With `--wandb` it reads no leaderboard file, so it has none of this.

The **Not ranked** tab has the runs that belong to no leaderboard, such as pilots and checks of a saved model. A binary model and a regression model have different metrics, so they never share a table.

Two more pages open from those:

- **A run:** click any row. It shows the scores, the chart of what the task found, its experiment, findings, folds, training curves, feature importance and settings.
- **Compare:** select two to six runs of one table to see what changed in their scores and settings.

Agents can use the `ml-dashboard` [skill](experiments.md#agent-workflows) to keep the page complete.

A finished run can take about a minute to appear complete in W&B. Until then it shows as running. Runs that were never sent to W&B are not in the page. The number of test rows is known once a leaderboard has a cross-validation run.

The page includes column names and findings. Treat it as project data and keep it out of Git.

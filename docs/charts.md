# Chart saved results and local data

From a library checkout, install the optional dependencies with `python -m pip install '.[charts]'`. For an existing Git dependency, use `machine-learning-lib[charts]` before the `@`. Plotly draws each figure once. Kaleido uses an installed Chrome or Chromium for PNG export. HTML includes Plotly.js and opens offline. Discovery works with the core install.

## Plot a completed run

Choose a completed run in the current project. An agent can use these commands directly.

```sh
ml runs --template example.search --task learning_curves --status completed --limit 1 --json
ml chart RUN_ID --list --json
ml chart RUN_ID learning_curve --json
ml chart RUN_ID cross_validation --point point_0 --json
```

Replace `RUN_ID` with the returned ID. Omit the chart name for the task's default. Use a name to request a particular view. Discovery lists available presets, source tables, metrics, options and reasons for missing views. With scalar scores alone it returns `no_chart_data` and the saved metrics.

```sh
ml chart RUN_ID learning_curve --metric units_mae \
  --title "Prediction error by training size" \
  --subtitle "Mean absolute error across validation folds" \
  --caption "The test set was scored only at the reporting point." --json
```

The JSON response includes the run ID, chart, source tables, metric, direction, selected point, absolute paths under `files`, and `warnings`. Embed `files.png` in chat and link `files.html` for exploration. When PNG tools are missing, the default export keeps the HTML and explains the omission. Use `--format html` to skip image export or `--format png` to require a PNG.

Each invocation writes to a new folder under the project's `exports/RUN_ID/charts/`. These commands read saved results without fitting, loading a model, publishing, or editing the run. Treat exports as project data. HTML contains plotted values and hover fields. Saved-run charts exclude index levels, declared key columns, and segments grouped by keys. Review custom labels and local file mappings before sharing.

## What each task can show

| Task | Default chart | Evidence and interpretation |
|---|---|---|
| `learning_curves` | `learning_curve` | Training fraction, validation means and fold SD from `curve`. The ring marks `report_at`. A test diamond appears once if scored. |
| `time_learning_curves` | `time_learning_curve` | Same view by trailing window length in days. One window produces a point. |
| `validation_curves` | `validation_curve` | Parameter sweep from `curve`. Numeric settings use a line, categorical settings use points. |
| `cross_validation` | `cross_validation` | One score per recorded fold with a mean for each split. Test points score different models on the same population. |
| `tune` | `tuning_history` | Trial scores and a running best for the original objective. Changing the displayed metric preserves the recorded winner and omits the running best. |
| `feature_selection` | `feature_selection` | Score by number of retained features, with feature names on hover. |
| `adversarial_validation` | `feature_drift` | Distances by method, missing rates, and the origin classifier's validation ROC AUC. |
| `train` | First available of `training_history`, `feature_importance`, `segments` | Recorded steps by split and metric, signed importance by saved rank, or segment scores. |
| `evaluate` | `segments` | Saved segment scores against the overall score. Use `--dimension Traffic` for one grouping. |

Candidate runs also support `cross_validation`. It uses the recorded point by default. Another `--point` shows validation only. Training history and importance require the corresponding diagnostic outputs and a supported estimator. The stopping split belongs to training. Missing observations stay missing. See the [nine-task walkthrough](task-examples.md) for runnable examples.

## Standard charts, without a preset

Use `table` for one saved table and `--data` for a local CSV or Parquet file. Local charts need no project and write under `./exports/charts/`.

```sh
ml chart CV_RUN_ID table --table folds --kind bar --x fold \
  --y validation/units_mae --y test/units_mae --json

ml chart --data monthly.csv --kind line --x month \
  --y actual --y forecast --color channel \
  --facet-col region --facet-row category \
  --title "Monthly sales by region and category" \
  --subtitle "Units sold through web and store channels" \
  --caption "Solid lines show sales. Dashed lines show forecasts." --json

ml chart --data observations.parquet --kind histogram --x amount --color channel --json
```

- Choose `line`, `bar`, `scatter`, `box` or `histogram`. Histograms count numeric x observations by default. Box plots use the samples within each x group.
- Repeat `--y` for measures on one scale. `--color` creates a shared categorical legend, including for numeric codes. With two measures and two groups, each panel has four series.
- Three `--facet-col` values make a 1 × 3 grid. Three `--facet-row` values make a 3 × 1 grid. Using both gives nine panels, including empty combinations.
- Lines and bars require one row per x within a series. Add a grouping field, use a scatter plot, or summarize the data first.
- Title, subtitle and caption apply once per figure. An empty string suppresses a preset's corresponding default. The run source remains visible.

## Use the same plots in Python

```python
import machine_learning_lib as ml
from machine_learning_lib import charts

views = ml.list_charts(run_id)
result = ml.chart(run_id, "learning_curve", metric="units_mae")
result.show()

sales = charts.line(
    monthly, x="month", metrics=["actual", "forecast"], color="channel",
    facet_col="region", facet_row="category", title="Monthly sales",
    subtitle="Units by channel", caption="Dashed lines show forecasts.",
)
```

Pass one of `y`, `metric` or `metrics` to the standard functions. A list of y columns works like `metrics`. A named **run** request uses `metric` to select a saved score. The prepared-frame function `charts.learning_curve(points, metric_label="MAE")` calls the same `charts.line` with fraction, score, split, optional SD, reporting flag and training counts. A preset can use the common grouping parameters as long as it keeps distinct splits separate.

Every call returns a `ChartResult` with `figure`, `data`, `metadata`, `warnings`, `show()`, `to_png()` (bytes), `to_html()` and `to_json()`. These use the in-memory figure. Adding a preset means preparing its rows, choosing a standard primitive and setting defaults. See [presets.py](../src/machine_learning_lib/charts/presets.py) and the [shared chart library](../src/machine_learning_lib/charts/base/).

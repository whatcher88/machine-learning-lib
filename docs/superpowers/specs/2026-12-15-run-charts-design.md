# Chart a saved experiment by run ID

Design for review · 15 December 2026

An agent should be able to answer “show me the learning curve” with one command. It supplies the run ID, shows the resulting PNG in chat and links the interactive HTML. The library knows which table holds the measurements, how to show variation across folds and where the test score belongs. No agent-written Python, no refit and no changes to the run.

## The agent experience

The following commands are proposed. Use the same project selection and JSON conventions as [the existing CLI](../../../src/machine_learning_lib/cli/commands.py).

```sh
ml chart RUN_ID --json
ml chart RUN_ID --list --json
ml chart RUN_ID learning_curve --metric units_mae --json
ml chart RUN_ID cross_validation --json
ml chart RUN_ID tuning_history --json
```

Each example refers to a compatible completed run. Without a chart name, choose the task's default. If the user asks for a specific chart, pass its name so the command cannot quietly return a different one. To find “the latest learning curve”, use `ml runs --template example.search --task learning_curves --status completed --limit 1 --json` and pin its ID. A single `train` run cannot answer a training-size question.

`--list` returns the default, chart names, available metrics, supported options, source tables and reasons for unavailable charts. Use the saved summary, plan and table descriptors. Read a relevant small table only where the values are needed to discover options. Listing requires neither Plotly nor a browser. Update [ml-results](../../../skills/ml-results/SKILL.md) with this workflow, including how to embed the returned PNG, link the HTML and report missing evidence.

This example uses the walkthrough's metric with an illustrative run ID and output paths.

```json
{
  "run_id": "learning_curves-example",
  "task": "learning_curves",
  "chart": "learning_curve",
  "metric": "units_mae",
  "direction": "min",
  "selected_point": "point_1",
  "tables": ["curve", "folds"],
  "files": {
    "png": "/project/exports/learning_curves-example/charts/learning_curve-a42/chart.png",
    "html": "/project/exports/learning_curves-example/charts/learning_curve-a42/chart.html"
  },
  "warnings": []
}
```

Return absolute paths in a small JSON object. Keep figure bytes and full rows out of stdout. The caller decides how to present them. A successful export never opens a browser window or posts to a service.

## Approaches

The selected approach is **one Plotly renderer with PNG and interactive HTML**. Both outputs use the same figure, so the displayed values, color assignments and labels agree. The PNG can appear directly in chat. HTML retains zoom and hover. The cost is [Kaleido and a compatible Chrome or Chromium installation](https://plotly.com/python/static-image-export/) for PNG generation.

- **Plotly with HTML alone** would simplify installation. It leaves the reader opening a separate file for the first look.
- **A React viewer with Recharts** would suit an existing web app. It adds a client and a separate image export path to a Python package with a CLI.

Polidato's `backend/services/charts/view.py` resolves the query first. Its `core.py` maps columns to shared renderers, and `result.py` owns output conversion. Its agent tool in `mcp/tools/chart_tools.py` can return an image directly. Here a saved run replaces the cube query. Use the pattern within this package, with no import from a sibling repository.

## One chart system

```text
ml chart / Python API
    → completed run and saved table descriptions
    → named ML chart or explicit table mapping
    → small set of plotted rows + validated ChartSpec + source details
    → shared Plotly renderer and theme
    → ChartResult → PNG and interactive HTML
```

A **named chart** answers an ML question. A **plot type** describes how to draw the answer. Learning curves and validation curves can share a line renderer while using different rules for the x-axis and for choosing a point. Keep these decisions separate.

1. **Resolve the run.** Follow [get_run and inspect_run](../../../src/machine_learning_lib/api/results.py). Read the selected project's local results, including already synced cloud runs. Load only required tables through `RunResult.table` so the store verifies their checksums. Use the saved plan for metric definitions and task options. Do not read today's template, retrain, load a model, import Optuna to inspect trials, sync automatically or query a tracker.
2. **Choose a chart.** One catalog defines each name, task compatibility, required columns, supported options, default priority and preparation function. Both discovery and rendering consult it. Each function prepares the plotted rows and assigns column roles. No chart-specific logic belongs in the CLI.
3. **Render consistently.** A small internal `ChartSpec` describes line, scatter or bar marks, x and y, series, labels, ordering, number formatting, optional fold spread, selected markers and references. Add primitives when a named chart needs them. The renderer knows nothing about run IDs, tables or how model selection works.
4. **Return the result.** A `ChartResult` exposes the figure, plotted data, provenance and warnings to Python callers, with methods to display, serialize and export. The CLI calls the same application function as `ml.chart(run_id, name=None, *, project=None, ...)` and writes the files. Keep Plotly imports lazy in a dedicated `charts` package. Ordinary training, inspection and worker environments should continue to work with the core install.

To add a named chart, register one definition and a function that turns saved columns into a specification. Add a fixture that exercises both discovery and the resulting traces. For example, the learning curve definition requires `curve.fraction` and `folds.train_rows`, maps the requested validation score and its SD to the line and whiskers, and adds the reported test marker. Its time-based counterpart reuses the same preparation with `window_days` and a different axis label.

### One-off plots

The proposed table mode covers questions outside the catalog. An agent can check whether larger training folds have lower validation error by mapping two columns to a scatterplot.

```sh
ml chart CV_RUN_ID table --table folds --kind scatter \
  --x train_rows --y validation/units_mae --json
```

Bind exact, ordinary columns from one saved table. Support `line`, `bar` and `scatter`, with an optional `--series` column. Require a numeric y. Scatter keeps each observation. Lines and bars require a unique x per series. Sort numeric x for lines and preserve declared category order otherwise. Reject ambiguous mappings with the usable columns and a suggestion such as adding `--series fold`. No arbitrary code, SQL, automatic averaging, cross-table joins or raw Plotly arguments. Only explicitly mapped fields enter the figure. Python developers can use the same mapping with an in-memory DataFrame through `charts.create_chart`.

## What each task should show

These are the proposed defaults for the [nine managed tasks](../../task-examples.md). Reuse the existing [experiment tables](../../../src/machine_learning_lib/tasks/experiments/search.py) and [fold measurements](../../../src/machine_learning_lib/tasks/cross_validation.py).

| Task | Named chart | What the reader sees |
|---|---|---|
| `learning_curves` | `learning_curve` | Validation mean against ascending `fraction` formatted as a percentage. Show the standard deviation (SD) across folds, training row counts on hover and the preset test point. |
| `time_learning_curves` | `time_learning_curve` | Same display with trailing `window_days` on x. One window produces a single point. |
| `cross_validation` | `cross_validation` | Validation and test dots by fold, with separate mean references and row counts. Each test dot scores a different model on the same test population. |
| `validation_curves` | `validation_curve` | Validation mean and SD by parameter `value`. Use the parameter name for the axis. Connect numeric values in ascending order. Show categories as separate points. |
| `tune` | `tuning_history` | Validation score by trial number, best objective so far as a step line, chosen trial highlighted, tested parameters on hover. This is hyperparameter tuning. |
| `feature_selection` | `feature_selection` | Validation score and SD by `n_features`, with the selected subset highlighted and retained names on hover. |
| `adversarial_validation` | `feature_drift` | Horizontal bars of `drift.distance` by feature, grouped by method. Show missing rates, undefined reasons and the saved mean origin ROC AUC separately from feature distances. Use `diagnostics` for fold scores. |
| `train` | First available of `training_history`, `feature_importance`, `segments` | Prefer step-by-step learning diagnostics, then ranked features, then segment scores. |
| `evaluate` | `segments` | Segment scores and population counts with the overall score as a reference. |

When a run only has a scalar score, return the score and a clear `no_chart_data` reason in discovery. Rendering a missing view reports what would have needed to be saved. Never manufacture a curve from a single final score.

### Shared diagnostics

- Offer `cross_validation` on search and learning runs using the selected point's `folds`. A supplied `--point POINT_ID` can show another point's validation folds. Missing test observations stay absent.
- `training_history` plots the recorded metric by `step`, separated by `split` and fold. Keep `stopping` distinct from outer validation. Default to the selected point. If several training metrics exist, give each its own panel unless `--metric` picks one.
- `feature_importance` keeps the original signs, method, scale and per-fit ranking. Show folds separately so a feature omitted by a top-k cutoff never becomes a zero.
- `segments` uses the selected metric, separates dimensions and allows `--dimension`. Preserve undefined reasons, row counts and fold coverage. Keep the overall reference out of the categories.
- Show these views only when their evidence exists. The predictions table alone lacks ground truth for ROC curves or calibration. Adding new evaluation outputs is separate work.

## Reading the numbers correctly

Use the saved headline metric and direction by default, falling back to the saved trainer objective for validation-only results. For another `--metric`, use its saved definition and measured values. Training history uses its own recorded metric names. Where there is no direction, omit the direction label. Adversarial validation always concerns population origin. Its task metric is `validation/roc_auc` even when the business objective is MAE.

For the candidate tables (`curve`, `trials` and `selection`), use `validation/<metric>` and `std/<metric>` as recorded. Whiskers represent one sample standard deviation across folds. Join fold details on `point_id`, with one row per fold. Draw the `test/<metric>` mean from the run summary once at the selected point, if recorded. A missing optional test metric gets a warning. Validate that the selection flag and run identity agree. Never turn missing test scores into zeros or connect them into a line.

The [walkthrough recipe](../../../tests/fixtures/example/templates/example.search.yaml) illustrates why the marker matters.

| Training fraction | Validation MAE | Fold SD | Test MAE |
|---|---:|---:|---:|
| 75% | 0.359866 | 0.120054 | — |
| 100% | 0.363880 | 0.125731 | 0.479132 |

The 75% point has lower validation error. The experiment fixed `report_at` at 100% before fitting. Label that point “Reported” and keep the single test marker there. The saved curve contains no training-set scores. Training loss over iterations answers a different question.

For tuning, validation curves and feature selection, honor the stored selection including tie-breaks. Compute running best using min or max only for the original tuning objective. If viewing another metric, retain the original selected trial, label the selection metric and omit the running-best line. Never select again during rendering.

## Presentation and delivery

Use a shared theme with readable units, a short title, metric direction when meaningful, consistent precision and a compact source line containing template, run ID and fold count where applicable. Distinguish validation with a solid line and circles, test with diamonds and the selected point with a ring or direct label. Reserve color consistently across charts. Keep essential labels, selection and scale visible in the PNG. Hover adds detail in HTML. Use gaps and warnings for missing optional values. Reject missing required evidence or inconsistent selection.

Offer an optional `charts` extra with Plotly and Kaleido. Keep Chrome external and load the image backend only for PNG requests. Bundle Plotly.js in [self-contained HTML](https://plotly.com/python-api-reference/generated/plotly.io.to_html.html) for offline use. Escape project-provided labels. Include only plotted fields and intended hover details. Never embed the full plan, source dataset or unrelated prediction fields. Treat exported files as local project data.

**Row identifiers.** The proposed default omits key dimensions. A [segment can group directly by ID](../../../tests/evaluation/test_segments.py#L103), which puts the ID in an ordinary label column. Before discovery or rendering, exclude DataFrame index levels and columns named in the saved `dataset.key` from chart roles. In `segments` and `fold_segments`, remove rows grouped by any key before exposing labels, including in table mode. Report the omission without logging values. Reject an explicit request for a key dimension. If no non-reference groups remain, mark the segment view unavailable. This rule handles declared keys. Project authors still control the content of their custom labels.

By default request both formats. If PNG rendering is unavailable, return HTML and an explicit warning with the missing dependency. An explicit `--format png` must fail clearly if unavailable. `--format html` skips the image backend. Never download a browser automatically. Use a fresh export directory for each invocation under `exports/<run_id>/charts/`. Follow existing atomic, no-overwrite export behavior. Keep the result database unchanged.

Unknown runs, incomplete runs, unsupported charts, ambiguous metrics and unavailable tables produce structured errors on stderr and exit code 2, following the CLI. Include actionable choices where possible. Do not fall back to a different chart or run. For a default request that produces only HTML, the agent should explain why the PNG is missing and link the interactive chart.

## Acceptance checks

- Exercise the CLI on the synthetic walkthrough with no agent-authored plotting script. Confirm lookup, default selection, discovery, an explicit metric and a one-off scatterplot. Check both output files and unchanged run records.
- Verify the two learning points above, one test diamond, one-window behavior, out-of-order fractions, CV fold identities, tuning with both directions and ties, categorical parameters, sparse segments and unavailable histories. Compare prepared rows to stored evidence before checking figure traces.
- Render a real PNG and open the offline HTML with networking disabled in a chart-enabled environment. Check readable labels, matching marks and tooltips. Test the missing-browser path separately.
- Check core-only imports and training, a synced run, a failed run, corrupt tables, invalid mappings and safely escaped labels. Cover mixed and key-only segment reports and ensure no key values appear in either output or the JSON response. Verify that rendering never enters training, model loading or publication.

## Boundaries and decisions

The requested outcome is direct agent access to standard, task-specific charts, with Plotly PNG and HTML selected for delivery. The command spelling, generic table mode, defaults, theme, handling of row keys, diagnostic fallbacks and file layout are design proposals. The builder may choose internal module names, exact styling, test organization and dependency pins after compatibility checks.

The proposed first release covers one saved run at a time. It leaves out a React dashboard, a second renderer, a new MCP server, a chart database, a new training task and changes to scoring. The existing agent CLI is enough to prove the workflow.

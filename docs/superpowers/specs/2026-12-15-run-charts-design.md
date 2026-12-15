# Standard Plotly charts and ML presets

Design for review · 15 December 2026

**A learning curve is a standard line chart with a particular choice of columns and options.** Build the chart library around that rule. A developer can plot any suitable DataFrame, a project can define a reusable ML preset, and an agent can request that preset by run ID. All three paths use the same drawing code.

## 1. Start with the base charts

The proposed public Python API works independently of training, project configuration and DuckDB. Each call returns the same `ChartResult`.

```python
from machine_learning_lib import charts

charts.line(data, x="month", y="sales", series="region", markers=True)
charts.bar(data, x="region", y="sales", orientation="horizontal")
charts.scatter(data, x="visits", y="sales", series="region")
```

`charts.line(data, ...)` is shorthand for `charts.create_chart(data, chart_type="line", ...)`. The bar and scatter functions follow the same rule. The dispatcher is useful when the type comes from a validated request. There is one implementation per primitive.

| Base chart | Standard parameters beyond x and y | Examples of reuse |
|---|---|---|
| `line` | Markers, straight or step lines, marker-only series, error bars | Learning curves, validation curves, training history, tuning |
| `bar` | Vertical or horizontal, grouped or stacked, category order | Feature importance, population drift, segment scores |
| `scatter` | Point symbol, numeric or categorical x, error bars | Fold scores, categorical parameter sweeps |

The base accepts tabular data, validates the column mappings, and applies a single theme. Shared options cover series, facets, ordering, axis titles and formats, precision, hover fields, highlighted points and reference lines. The caller supplies values for error bars, highlights and references. The base never calculates model statistics or selects a winner. Reject unsupported options with the list of allowed values.

```text
charts/
    base/
        core.py           create_chart, validation and dispatch
        primitives/       line.py, bar.py, scatter.py
        style.py          palette, axes, typography, legend and hover defaults
        result.py         ChartResult, display and export
    presets/              learning_curve.py, cross_validation.py, tuning_history.py, …
    runs.py               saved tables → prepared rows and preset arguments
    catalog.py            available names, compatible tasks and required inputs
```

Within the chart library, only `base/` imports Plotly, creates traces or updates a figure. The public `charts` module re-exports the standard functions and presets. A `ChartResult` exposes the figure, plotted rows and warnings, plus methods to display it or produce PNG, HTML and figure JSON. A run-backed result also identifies the source run and tables.

**Extension rule.** A new plot type such as a histogram needs a base primitive, its options and a registration in the dispatcher. A new use of an existing line chart needs only a preset and, for saved runs, a data mapping and catalog entry. Adding a preset must leave the Plotly code unchanged.

## 2. A learning curve is a parameterized line chart

The run reader prepares three rows from the [walkthrough](../../../tests/fixtures/example/templates/example.search.yaml). It reads the validation mean and sample standard deviation (SD) from `curve`, collects the training sizes by `point_id` from `folds`, and supplies the recorded test mean once at the reported point.

| fraction | split | score | sd | reported | train_rows |
|---:|---|---:|---:|---|---|
| 0.75 | Validation | 0.359866 | 0.120054 | false | 2, 4 |
| 1.00 | Validation | 0.363880 | 0.125731 | true | 2, 5 |
| 1.00 | Test | 0.479132 | — | false | 2, 5 |

The `reported` flag highlights the validation point chosen by `report_at`. Test has its own diamond. There is no test row at 75%. The lower validation error at 75% does not change the preset reporting point.

This is the entire proposed drawing function for that preset. It can also receive prepared rows directly in a notebook.

```python
from .. import base

def learning_curve(points, *, metric_label):
    return base.line(
        points,
        x="fraction",
        y="score",
        series="split",
        x_label="Training size",
        x_format="percent",
        y_label=metric_label,
        title="Learning curve",
        markers=True,
        error_y="sd",
        highlight="reported",
        hover=["train_rows"],
        series_options={"Test": {"mode": "markers", "symbol": "diamond"}},
    )
```

The standard line chart owns sorting, legends, markers, gaps, error bars and display formatting. A missing SD omits the whisker. A single observation stays visible. The same options work on any DataFrame with the corresponding columns. `time_learning_curve` changes the x mapping to `window_days`, the title and the axis formatting. Both presets can share their common arguments.

## 3. Other ML presets use the same base

| Preset | Base chart | Mapping and parameters |
|---|---|---|
| `learning_curve` | `line` | Training fraction × score, split series, percentage x, fold SD and reported point |
| `time_learning_curve` | `line` | Trailing days × score, same split and uncertainty options |
| `validation_curve` | `line` or `scatter` | Parameter value × score, with fold SD. Use unconnected points for categories. |
| `cross_validation` | `scatter` | Fold × score, validation and test series with separate mean references and row counts on hover |
| `tuning_history` | `line` | Trial × score, markers for trials, step line for best so far, chosen trial highlighted and parameters on hover |
| `feature_selection` | `line` | Number of features × score, fold SD, retained names on hover and selected subset highlighted |
| `training_history` | `line` | Step × value, series by recorded split and panels by fold and metric |
| `feature_importance` | `bar` | Feature × signed value, horizontal, ordered by saved rank within each fit |
| `feature_drift` | `bar` | Feature × distance, horizontal, panels by method and missing rates on hover |
| `segments` | `bar` | Segment × score, panels by dimension and overall score as a reference |

A second example shows how a different preset uses the same framework.

```python
def feature_importance(rows):
    return base.bar(
        rows,
        x="feature",
        y="value",
        orientation="horizontal",
        facet_col="fold",
        order_by="rank",
        title="Feature importance",
    )
```

The bar primitive handles orientation and per-panel ordering. A change to the palette or a fix to horizontal tick labels reaches every bar chart through the base.

## 4. Connect saved runs to presets

The catalog binds [the nine tasks](../../task-examples.md) to the following default views. The same entries drive discovery and rendering. Keep task-specific column names and statistical rules in the run reader. The CLI only parses the request and delivers the result.

| Task | Source | Default preset |
|---|---|---|
| `learning_curves` | `curve` + `folds` | `learning_curve` |
| `time_learning_curves` | `curve` + `folds` | `time_learning_curve` |
| `validation_curves` | `curve` + `folds` | `validation_curve` |
| `cross_validation` | `folds` | `cross_validation` |
| `tune` | `trials` + `folds` | `tuning_history` |
| `feature_selection` | `selection` + `folds` | `feature_selection` |
| `adversarial_validation` | `drift` + `diagnostics` | `feature_drift` |
| `train` | Optional fit and evaluation tables | First available of `training_history`, `feature_importance`, `segments` |
| `evaluate` | `segments` if recorded | `segments` |

Use [the stored run and plan](../../../src/machine_learning_lib/api/results.py), including already synced cloud results. Load required tables through `RunResult.table` to verify checksums. A chart must never retrain, rescore, load a model, consult today's template, sync automatically or write to the run. Reading tuning trials requires no Optuna installation.

### Rules for preparing the data

- **Scores.** Use the saved headline metric and direction, falling back to the saved trainer objective for validation-only results. For `--metric`, use its saved definition and measured values. Omit the direction if unknown.
- **Candidates.** Read `validation/<metric>` and `std/<metric>` from [the candidate table](../../../src/machine_learning_lib/tasks/experiments/search.py). Verify that its selected row matches the run. Attach one test observation from `test/<metric>` at the selected x when available. Warn if optional scores are missing. Never invent training scores, fill gaps with zeros or connect test points across candidates.
- **Selection.** Learning curves honor `report_at`. Searches honor the recorded winner, including tie-breaks. The tuning reader computes a running minimum or maximum in trial order only for the original objective. When plotting another metric, retain the winner, label the selection metric and omit the running-best series.
- **Folds.** Offer `cross_validation` on search and learning runs too. Default to the selected point, or use `--point POINT_ID` for another point's validation folds. Each [test dot](../../../src/machine_learning_lib/tasks/cross_validation.py) describes a different model scoring the same population.
- **Diagnostics.** Use the recorded history metrics and preserve the distinction between stopping and outer validation. Keep per-fit importance ranks, methods and scales. A feature missing after a top-k cutoff has no observation. For drift, report the separate origin ROC AUC and preserve undefined reasons. For segments, keep the overall reference out of the categories and retain counts, reasons and fold coverage. Allow `--dimension`.
- **Availability.** Offer a preset only when its evidence exists. A scalar-only run gets its score and a `no_chart_data` reason in discovery. Rendering a missing view explains what needed to be saved. Predictions alone lack ground truth for ROC curves and calibration.

## 5. The agent calls the preset

```text
ml chart RUN_ID learning_curve --json
    → read the saved curve, folds and summary
    → learning_curve(points, metric_label="MAE (units)")
    → base.line(...) → create_chart(chart_type="line", ...)
    → ChartResult → PNG for chat and interactive HTML
```

The agent supplies no Python, Plotly configuration or column mappings. A Python developer can request the same view with `ml.chart(run_id, "learning_curve")`. Both entry points call the same application function.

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

### Direct access to the base charts

The proposed table mode lets agents request the same standard charts directly. An agent can check whether larger training folds have lower validation error by mapping two columns to a scatterplot.

```sh
ml chart CV_RUN_ID table --table folds --kind scatter \
  --x train_rows --y validation/units_mae --json
```

Bind exact, ordinary columns from one saved table. Support `line`, `bar` and `scatter`, with an optional `--series` column. Require a numeric y. Scatter keeps each observation. Lines and bars require a unique x per series. Sort numeric x for lines and preserve declared category order otherwise. Reject ambiguous mappings with the usable columns and a suggestion such as adding `--series fold`. No arbitrary code, SQL, automatic averaging, cross-table joins or raw Plotly arguments. Only explicitly mapped fields enter the figure. Python developers can use the same mapping with an in-memory DataFrame through `charts.create_chart`. The table command uses the same dispatcher and styling as the presets.

## Presentation and delivery

Use a shared theme with readable units, a short title, metric direction when meaningful, consistent precision and a compact source line containing template, run ID and fold count where applicable. For ML presets, use circles for validation, diamonds for test and a ring or direct label for the selected point. Set these roles through standard series options and keep the palette in the base. Reserve color consistently across charts. Keep essential labels, selection and scale visible in the PNG. Hover adds detail in HTML. Use gaps and warnings for missing optional values. Reject missing required evidence or inconsistent selection.

Offer an optional `charts` extra with Plotly and Kaleido. Keep Chrome external and load the image backend only for PNG requests. Bundle Plotly.js in [self-contained HTML](https://plotly.com/python-api-reference/generated/plotly.io.to_html.html) for offline use. Escape project-provided labels. Include only plotted fields and intended hover details. Never embed the full plan, source dataset or unrelated prediction fields. Treat exported files as local project data.

**Row identifiers.** The proposed default omits key dimensions. A [segment can group directly by ID](../../../tests/evaluation/test_segments.py#L103), which puts the ID in an ordinary label column. Before discovery or rendering, exclude DataFrame index levels and columns named in the saved `dataset.key` from chart roles. In `segments` and `fold_segments`, remove rows grouped by any key before exposing labels, including in table mode. Report the omission without logging values. Reject an explicit request for a key dimension. If no non-reference groups remain, mark the segment view unavailable. This rule handles declared keys. Project authors still control the content of their custom labels.

For run exports, request both formats by default. If PNG rendering is unavailable, return HTML and an explicit warning with the missing dependency. An explicit `--format png` must fail clearly if unavailable. `--format html` skips the image backend. Never download a browser automatically. Use a fresh export directory for each invocation under `exports/<run_id>/charts/`. Follow existing atomic, no-overwrite export behavior. Keep the result database unchanged.

Unknown runs, incomplete runs, unsupported charts, ambiguous metrics and unavailable tables produce structured errors on stderr and exit code 2, following the CLI. Include actionable choices where possible. Do not fall back to a different chart or run. For a default request that produces only HTML, the agent should explain why the PNG is missing and link the interactive chart.

## Approaches and precedent

The design follows Fortify's `evaluation/chart/base/core.py` and `evaluation/chart/learning_curve.py`. Its learning curve calls `create_chart(chart_type="line", ...)`. Galgo provides shared line and bar functions and templates, but its learning curve also builds traces directly. That would put chart maintenance in both the base and the ML code. Polidato separates query resolution, rendering and delivery in `services/charts/`. Here the saved run reader takes the place of the query.

The selected approach is **one Plotly renderer with PNG and interactive HTML**. Both outputs use the same figure, so the displayed values, color assignments and labels agree. The PNG can appear directly in chat. HTML retains zoom and hover. The cost is [Kaleido and a compatible Chrome or Chromium installation](https://plotly.com/python/static-image-export/) for PNG generation.

- **Plotly with HTML alone** would simplify installation. It leaves the reader opening a separate file for the first look.
- **A React viewer with Recharts** would suit an existing web app. It adds a client and a separate image export path to a Python package with a CLI.

## Acceptance checks

- Build line, bar and scatter charts from a plain DataFrame without a project or run. Verify shared styling, valid options, numeric ordering, categories, single observations and rejection of bad column mappings.
- Verify that calling the learning-curve preset produces the same figure as calling the standard line chart with the displayed parameters and prepared rows. Check the analogous bar case with feature importance. A change to a base style must appear in both direct and preset calls.
- Enforce the dependency boundary. No Plotly imports or figure manipulation in the presets, run reader or CLI. No ML task names, run IDs or storage access in the drawing primitives.
- Exercise the CLI on the synthetic walkthrough with no agent-authored plotting script. Confirm lookup, default selection, discovery, an explicit metric and a one-off scatterplot. Check both output files and unchanged run records.
- Verify the two learning points above, one test diamond, one-window behavior, out-of-order fractions, CV fold identities, tuning with both directions and ties, categorical parameters, sparse segments and unavailable histories. Compare prepared rows to stored evidence before checking figure traces.
- Render a real PNG and open the offline HTML with networking disabled in a chart-enabled environment. Check readable labels, matching marks and tooltips. Test the missing-browser path separately.
- Check core-only imports and training, a synced run, a failed run, corrupt tables, invalid mappings and safely escaped labels. Cover mixed and key-only segment reports and ensure no key values appear in either output or the JSON response. Verify that rendering never enters training, model loading or publication.

## Boundaries and decisions

The core requirement is a reusable Plotly chart library with ML presets expressed as parameters of those same charts. Agents should access them directly. PNG and interactive HTML are the selected outputs. The initial set of three primitives, function names, generic table command, visual defaults, handling of row keys and file layout are proposals. The builder may choose internal module names, exact styling, test organization and dependency pins after compatibility checks.

The proposed first release supports standalone DataFrames and one saved run at a time. It leaves out a React dashboard, a second renderer, a new MCP server, a chart database, a new training task and changes to scoring.

# Standard Plotly charts for EDA and ML

Design for review · 15 December 2026

**A learning curve is a standard line chart with a particular choice of columns and options.** Build the chart library around that rule. A developer can plot any suitable DataFrame, a project can define a reusable ML preset, and an agent can request that preset by run ID. All three paths use the same drawing code.

## 1. One chart API for exploratory data analysis and ML

Every base chart accepts the same column mappings. A developer can explore a DataFrame before there is a project, a model or a saved run. ML presets supply defaults for the same parameters. Both return a `ChartResult`.

```python
from machine_learning_lib import charts

charts.line(data, x="month", y="sales", color="channel")
charts.bar(totals, x="region", metric="sales", color="channel")
charts.scatter(data, x="visits", y="sales", facet_col="region")

charts.line(
    monthly,
    x="month",
    y=["actual", "forecast"],
    color="channel",
    facet_col="region",
    facet_row="category",
    title="Monthly sales by region",
    subtitle="Actual and forecast sales by product category and channel",
    caption="Solid lines show actual sales. Dashed lines show forecasts.",
)
```

### Column mappings

| Parameter | Example | Meaning |
|---|---|---|
| `x` | `"month"` | The horizontal coordinate or grouping column. Horizontal bars swap the displayed axes. |
| `y` | `"sales"` or `["actual", "forecast"]` | One measured column or an ordered list of measured columns on the same axis. |
| `metric` | `"sales"` | Equivalent to `y="sales"`. |
| `metrics` | `["actual", "forecast"]` | Equivalent to passing the same list to `y`. |
| `color` | `"channel"` | Each distinct value creates a series within a panel and an entry in the shared legend. Numeric group codes such as folds are categorical here. |
| `facet_col` | `"region"` | Each distinct region gets a column of panels. |
| `facet_row` | `"category"` | Each distinct category gets a row of panels. |

When supplying measures, use one of `y`, `metric` or `metrics` per call. Resolve the aliases to `y` before merging preset defaults. Pass a single name for one measure or an ordered list for several. Reject conflicting arguments, empty lists, duplicate names, unknown columns and nonnumeric measures. An existing DataFrame column named `metric` or `value` remains available, including in training history. Use private names for any columns needed while reshaping. Leave the caller's DataFrame unchanged.

### Title, subtitle and caption

Every base chart and ML preset accepts three optional plain-text parameters. The base places each once per figure, even when the figure contains a grid of panels.

| Python | CLI | Placement and purpose |
|---|---|---|
| `title` | `--title` | The main heading above the chart. Name the subject or comparison. |
| `subtitle` | `--subtitle` | A smaller line below the title. Give context such as the population, date range, metric or evaluation split. |
| `caption` | `--caption` | A note below the plot, axis labels and legend. Explain the source, methodology or an exception that affects interpretation. |

For example, the walkthrough's learning curve could read as follows.

```text
Prediction error by training size
Mean absolute error in units across two validation folds

              [ Learning curve ]
              [ Shared legend ]

Whiskers show one standard deviation across folds.
Only the 100% training fraction was scored on the test set.
```

Base charts leave omitted fields blank. Presets may supply defaults from the recorded evidence. A caller can replace each field independently or pass an empty string to suppress its default. Keep facet labels local to their panels. Keep any automatic run attribution separate from the caption so a custom note preserves the source.

The shared theme sets text size, spacing and alignment. Escape markup, preserve explicit line breaks and wrap long text to the figure width. Reserve space only for visible text. The same content must remain readable in the exported PNG and interactive HTML without hovering, clipping or overlapping the axes, legend or facet labels.

### What appears in the legend

| Measures | Color mapping | Result inside each panel |
|---|---|---|
| `y="sales"` | Omitted | One series. Hide the redundant legend. |
| `y="sales"` | `color="channel"` | Web and Store share one plot, each with its own color and legend entry. |
| `y=["actual", "forecast"]` | Omitted | Two series, colored and labeled by measure in the supplied order. |
| `y=["actual", "forecast"]` | `color="channel"` | Four series. Web and Store keep their colors. Actual and Forecast use distinct styles. |

For multiple measures with color, identify each series by the pair of group and measure. Label entries “Web · Actual”, “Web · Forecast”, “Store · Actual” and “Store · Forecast”. Use solid and dashed lines, different point symbols or bar patterns according to the primitive. Keep grouped bars side by side. Never silently combine measures or assign a second axis. Choose measures with comparable units for a common axis.

### How the panel grid works

The grid size is **distinct row values × distinct column values**. An omitted dimension contributes one. Color and measure count only change the series inside each panel.

| Mapping with three regions and three categories | Rows × columns | Panels |
|---|---:|---:|
| Neither facet | 1 × 1 | 1 |
| `facet_col="region"` | 1 × 3 | 3 |
| `facet_row="category"` | 3 × 1 | 3 |
| Both | 3 × 3 | 9 |

In the monthly example, use one row per month, region, category and channel. Each populated panel can contain up to four lines. The whole figure has one four-entry legend.

```text
                   North          Central          South
                ┌───────────┬───────────────┬─────────────┐
Electronics     │   plot    │     plot      │    plot     │
                ├───────────┼───────────────┼─────────────┤
Home            │   plot    │     plot      │    plot     │
                ├───────────┼───────────────┼─────────────┤
Clothing        │   plot    │     plot      │    plot     │
                └───────────┴───────────────┴─────────────┘
```

Determine the levels and palette across the whole figure before splitting into panels. Use explicit ordering if supplied, then the order of an ordered categorical column, otherwise first appearance. Place the first row at the top and first column at the left. Share a single legend across panels. Toggling an entry in HTML toggles that series everywhere. Use common scales for comparable measures. If a combination is absent, keep its cell empty. Do not wrap columns, renumber groups or fill absent observations with zeros.

### Which base charts to provide

`charts.line(data, ...)` is shorthand for `charts.create_chart(data, chart_type="line", ...)`. The other functions follow the same rule. The dispatcher is useful when the type comes from a validated request. There is one implementation per primitive.

| Base chart | Options or behavior | Examples of reuse |
|---|---|---|
| `line` | Markers, straight or step lines, marker-only series, error bars | Trends, learning curves, validation curves, training history, tuning |
| `bar` | Vertical or horizontal, grouped or stacked, category order | Category summaries, feature importance, drift, segment scores |
| `scatter` | Point symbol, numeric or categorical x, error bars | Relationships, fold scores, categorical parameter sweeps |
| `histogram` | Suggested for EDA. Bin numeric x with common edges across groups and panels. Omit y to count observations. | Feature distributions and train versus test comparisons |
| `box` | Suggested for EDA. Summarize repeated y observations by x group. | Spread, skew and outliers by category |

Start with line, bar and scatter for the ML presets. Histogram and box are the first proposed additions for exploratory data analysis. For a histogram with measured columns, require an explicit bin statistic such as sum or mean. A count histogram needs only x. A box plot or scatterplot preserves repeated samples. For lines and bars, check uniqueness of x **within each panel, color group and measure**. Duplicate x values across those groups are expected. Reject ambiguous duplicates within a series and suggest grouping or preparing an explicit summary.

The base handles shared styling, axis titles and formats, precision, hover fields, highlighted points and reference lines. The caller supplies values for error bars, highlights and references. The base never calculates model statistics or selects a winner. Reject unsupported options with the list of allowed values.

```text
charts/
    base/
        core.py           create_chart, mapping validation, reshaping and dispatch
        primitives/       line.py, bar.py, scatter.py
        style.py          palette, axes, typography, legend and hover defaults
        result.py         ChartResult, display and export
    presets/              learning_curve.py, cross_validation.py, tuning_history.py, …
    runs.py               saved tables → prepared rows and preset arguments
    catalog.py            available names, compatible tasks and required inputs
```

Within the chart library, only `base/` imports Plotly, creates traces or updates a figure. The public `charts` module re-exports the standard functions and presets. The base computes the panel and series assignments once for all primitive types. The same normalized data feeds the PNG and the interactive HTML. A `ChartResult` exposes the figure, plotted rows and warnings, plus methods to display it or produce PNG, HTML and figure JSON. A run-backed result also identifies the source run and tables.

**Extension rule.** A new plot type such as a heatmap needs a base primitive, its options and a registration in the dispatcher. A new use of an existing line chart needs only a preset and, for saved runs, a data mapping and catalog entry. Adding a preset must leave the Plotly code unchanged.

## 2. A learning curve is a parameterized line chart

The run reader prepares three rows from the [walkthrough](../../../tests/fixtures/example/templates/example.search.yaml). It reads the validation mean and sample standard deviation (SD) from `curve`, collects the training sizes by `point_id` from `folds`, and supplies the recorded test mean once at the reported point.

| fraction | split | score | sd | reported | train_rows |
|---:|---|---:|---:|---|---|
| 0.75 | Validation | 0.359866 | 0.120054 | false | 2, 4 |
| 1.00 | Validation | 0.363880 | 0.125731 | true | 2, 5 |
| 1.00 | Test | 0.479132 | — | false | 2, 5 |

The `reported` flag highlights the validation point chosen by `report_at`. Test has its own diamond. There is no test row at 75%. The lower validation error at 75% does not change the preset reporting point.

The public preset accepts the common mappings. Resolve `metric` or `metrics` into `y` before calling this drawing function. Its defaults match the prepared table. A notebook can pass extra grouping columns such as region or category on its own prepared rows.

```python
from .. import base

def learning_curve(
    points, *, metric_label, x="fraction", y="score",
    color="split", facet_col=None, facet_row=None,
    title="Learning curve", subtitle=None, caption=None,
):
    return base.line(
        points,
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        x_label="Training size" if x == "fraction" else x,
        x_format="percent" if x == "fraction" else "number",
        y_label=metric_label,
        title=title,
        subtitle=subtitle,
        caption=caption,
        markers=True,
        error_y="sd" if y == "score" else None,
        highlight="reported",
        hover=["train_rows"],
        series_options=(
            {"Test": {"mode": "markers", "symbol": "diamond"}}
            if color == "split" else {}
        ),
    )
```

The standard line chart owns sorting, legends, markers, gaps, error bars and display formatting. When a preset mapping changes, validate the result against the prepared rows. In particular, keep validation and test observations separate through color or a facet. Reject a mapping that would connect them. Only attach the recorded SD to its matching score. A missing SD omits the whisker. A single observation stays visible. The same options work on any DataFrame with the corresponding columns. `time_learning_curve` changes the x mapping to `window_days`, the title and the axis formatting. Both presets can share their common arguments.

## 3. Other ML presets use the same base

| Preset | Base chart | Mapping and parameters |
|---|---|---|
| `learning_curve` | `line` | Training fraction × score, split series, percentage x, fold SD and reported point |
| `time_learning_curve` | `line` | Trailing days × score, same split and uncertainty options |
| `validation_curve` | `line` or `scatter` | Parameter value × score, with fold SD. Use unconnected points for categories. |
| `cross_validation` | `scatter` | Fold × score, validation and test series with separate mean references and row counts on hover |
| `tuning_history` | `line` | Trial × score, markers for trials, step line for best so far, chosen trial highlighted and parameters on hover |
| `feature_selection` | `line` | Number of features × score, fold SD, retained names on hover and selected subset highlighted |
| `training_history` | `line` | `x="step"`, `y="value"`, `color="split"`, `facet_col="fold"`, `facet_row="metric"` with independent y scales for different units |
| `feature_importance` | `bar` | Feature × signed value, horizontal, ordered by saved rank within each fit |
| `feature_drift` | `bar` | Feature × distance, horizontal, panels by method and missing rates on hover |
| `segments` | `bar` | Segment × score, panels by dimension and overall score as a reference |

A second example shows how a different preset uses the same framework.

```python
def feature_importance(
    rows, *, x="feature", y="value", color=None,
    facet_col="fold", facet_row=None,
    title="Feature importance", subtitle=None, caption=None,
):
    return base.bar(
        rows,
        x=x,
        y=y,
        color=color,
        facet_col=facet_col,
        facet_row=facet_row,
        orientation="horizontal",
        order_by="rank",
        title=title,
        subtitle=subtitle,
        caption=caption,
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
ml chart RUN_ID learning_curve --metric units_mae \
  --title "Prediction error by training size" \
  --subtitle "Mean absolute error in units across two validation folds" \
  --caption "Only the 100% training fraction was scored on the test set." --json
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

The proposed table mode lets agents request the same standard charts directly. In a CV run, validation and test scores can share the same axis. In a run that recorded iterative history, split determines the legend, fold determines the column and the recorded metric determines the row.

```sh
ml chart CV_RUN_ID table --table folds --kind bar \
  --x fold --y validation/units_mae --y test/units_mae --json

ml chart CV_RUN_ID table --table training_history --kind line \
  --x step --y value --color split --facet-col fold --facet-row metric --json
```

For EDA before training, the proposed `--data` option takes a local CSV or Parquet file in place of a saved run. The following example uses illustrative columns.

```sh
ml chart --data monthly.csv --kind line --x month \
  --y actual --y forecast --color channel \
  --facet-col region --facet-row category \
  --title "Monthly sales by region" \
  --subtitle "Actual and forecast sales by product category and channel" \
  --caption "Solid lines show actual sales. Dashed lines show forecasts." --json
```

The three text flags work on named charts, saved tables and local files. The generic CLI spells the measure as a repeatable `--y`. Use `--color`, `--facet-col` and `--facet-row` for the same groupings as Python. On a named run chart, `--metric units_mae` first selects the saved scoring metric. The preset maps it to the prepared score column. The agent can rely on the preset defaults and only request supported grouping overrides.

Both generic paths bind exact columns from one input. Use the same validation and styling as the presets. Keep existing user columns named `metric` or `value` intact. Report ambiguous mappings with the available columns and a suggestion such as adding `--color fold`. No arbitrary code, SQL, implicit aggregation, cross-table joins or raw Plotly arguments. Read only explicitly requested fields for local files where the format permits. Local EDA needs no project or training run. Write to a fresh directory under `exports/charts/` in the working directory and omit run-specific metadata.

## Presentation and delivery

Use a shared theme with readable units, metric direction when meaningful, consistent precision and a compact source line containing template, run ID and fold count where applicable. For ML presets, use circles for validation, diamonds for test and a ring or direct label for the selected point. Set these roles through standard series options and keep the palette in the base. Reserve color consistently across charts. Keep essential labels, selection and scale visible in the PNG. Hover adds detail in HTML. Use gaps and warnings for missing optional values. Reject missing required evidence or inconsistent selection.

Offer an optional `charts` extra with Plotly and Kaleido. Keep Chrome external and load the image backend only for PNG requests. Bundle Plotly.js in [self-contained HTML](https://plotly.com/python-api-reference/generated/plotly.io.to_html.html) for offline use. Escape project-provided labels. Include only plotted fields and intended hover details. Never embed the full plan, source dataset or unrelated prediction fields. Treat exported files as local project data.

**Row identifiers.** For saved runs, the proposed default omits key dimensions. A [segment can group directly by ID](../../../tests/evaluation/test_segments.py#L103), which puts the ID in an ordinary label column. Before discovery or rendering, exclude DataFrame index levels and columns named in the saved `dataset.key` from chart roles. In `segments` and `fold_segments`, remove rows grouped by any key before exposing labels, including in table mode. Report the omission without logging values. Reject an explicit request for a key dimension. If no non-reference groups remain, mark the segment view unavailable. This rule handles declared keys. Project authors still control the content of their custom labels. Standalone data has no saved key policy. Include only explicitly mapped fields and never add the index automatically.

For CLI exports, request both formats by default. If PNG rendering is unavailable, return HTML and an explicit warning with the missing dependency. An explicit `--format png` must fail clearly if unavailable. `--format html` skips the image backend. Never download a browser automatically. For saved runs, use a fresh export directory for each invocation under `exports/<run_id>/charts/`. Follow existing atomic, no-overwrite export behavior. Keep the result database unchanged.

Unknown runs, incomplete runs, unsupported charts, ambiguous metrics and unavailable tables produce structured errors on stderr and exit code 2, following the CLI. Include actionable choices where possible. Do not fall back to a different chart or run. For a default request that produces only HTML, the agent should explain why the PNG is missing and link the interactive chart.

## Approaches and precedent

The design follows Fortify's `evaluation/chart/base/core.py` and `evaluation/chart/learning_curve.py`. Its learning curve calls `create_chart(chart_type="line", ...)`. Galgo provides shared line and bar functions and templates, but its learning curve also builds traces directly. That would put chart maintenance in both the base and the ML code. Polidato separates query resolution, rendering and delivery in `services/charts/`. Here the saved run reader takes the place of the query.

The selected approach is **one Plotly renderer with PNG and interactive HTML**. Both outputs use the same figure, so the displayed values, color assignments and labels agree. The PNG can appear directly in chat. HTML retains zoom and hover. The cost is [Kaleido and a compatible Chrome or Chromium installation](https://plotly.com/python/static-image-export/) for PNG generation.

- **Plotly with HTML alone** would simplify installation. It leaves the reader opening a separate file for the first look.
- **A React viewer with Recharts** would suit an existing web app. It adds a client and a separate image export path to a Python package with a CLI.

## Acceptance checks

- Check title, subtitle and caption independently and together on a single panel and a faceted grid. Verify preset overrides, omission, empty strings, multiline text and escaping. Inspect PNG and narrow HTML output for one heading block, one caption below the legend and no clipped text or unused space.
- Build line, bar and scatter charts from a plain DataFrame without a project or run. Verify shared styling, valid options, numeric ordering, categories, single observations and rejection of bad column mappings.
- Check `y`, `metric` and `metrics` equivalence, conflicting arguments and existing columns with those names. Confirm the input frame is unchanged. Verify that repeated CLI `--y` flags produce the same ordered measures as the Python list.
- For three regions and three categories, verify 1 × 1, 1 × 3, 3 × 1 and 3 × 3 layouts. With two channels and two measures in every cell, expect four distinct legend entries and 36 series across nine panels. Remove one group combination and verify a blank cell, identical colors, stable ordering and shared legend toggling. Test repeated x across facets separately from an ambiguous duplicate inside one series.
- Verify that calling the learning-curve preset produces the same figure as calling the standard line chart with the displayed parameters and prepared rows. Check the analogous bar case with feature importance. A change to a base style must appear in both direct and preset calls.
- Enforce the dependency boundary. No Plotly imports or figure manipulation in the presets, run reader or CLI. No ML task names, run IDs or storage access in the drawing primitives.
- Exercise the CLI on the synthetic walkthrough with no agent-authored plotting script. Confirm lookup, default selection, discovery, an explicit metric and the generic table examples. Check local EDA before any project exists. Check both output files and unchanged run records.
- Verify the two learning points above, one test diamond, one-window behavior, out-of-order fractions, CV fold identities, tuning with both directions and ties, categorical parameters, sparse segments and unavailable histories. Compare prepared rows to stored evidence before checking figure traces.
- Render a real PNG and open the offline HTML with networking disabled in a chart-enabled environment. Check readable labels, matching marks and tooltips. Test the missing-browser path separately.
- Check core-only imports and training, a synced run, a failed run, corrupt tables, invalid mappings and safely escaped labels. Cover mixed and key-only segment reports and ensure no key values appear in either output or the JSON response. Verify that rendering never enters training, model loading or publication.

## Boundaries and decisions

The core requirement is a reusable Plotly chart library for EDA and ML. Base charts and ML presets share x, one or more y measures, color and both facet dimensions. Agents should access them directly. PNG and interactive HTML are the selected outputs. The alias spellings, combined metric and color styles, starting set of three primitives, proposed histogram and box charts, local file command, handling of row keys and file layout are design choices for review. The builder may choose internal module names, exact styling, test organization and dependency pins after compatibility checks.

The proposed first release accepts a standalone DataFrame, a local file or one saved run at a time. It leaves out a React dashboard, a second renderer, a new MCP server, a chart database, a new training task and changes to scoring.

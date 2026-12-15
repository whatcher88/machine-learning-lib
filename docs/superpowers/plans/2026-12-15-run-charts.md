# Run Charts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build reusable Plotly charts and generate them from saved experiment outputs or local EDA data without agent-authored Python.

**Architecture:** One normalization and layout path feeds standard Plotly primitives. Presets supply parameters, run readers prepare measured rows, and the CLI exports the same ChartResult returned to Python.

**Tech Stack:** Python 3.11, pandas, Plotly, Kaleido, DuckDB, argparse and pytest.

**Spec:** [Standard Plotly charts for EDA and ML](../specs/2026-12-15-run-charts-design.md)

## Global Constraints

- Optional `charts` extra. Only the chart base imports Plotly. Use offline HTML and external Chrome for PNG.
- Reuse verified result tables in a completed local or synced run. Never dispatch training, load a model, reselect a winner, publish or mutate a run.
- Use `x`, one of `y` / `metric` / `metrics`, `color`, `facet_col`, `facet_row`, `title`, `subtitle` and `caption`. Keep a single legend across the grid.
- Paths below are relative to the repository. Package modules live under `src/machine_learning_lib/`.

## Review Focus

1. Metric names colliding with actual columns and numeric grouping codes must preserve their values.
2. Sparse facet combinations must retain the full grid and one legend per series.
3. A validation winner can differ from a preset reporting point. The sole test marker must stay at the recorded point.
4. A segment label can contain a key. Exclude key dimensions before exposing labels in discovery, named charts or generic mappings.
5. Missing PNG dependencies should permit HTML by default and fail an explicit PNG request.

---

### Task 1: Shared primitives and delivery

**Files:** Create `charts/base/{core,style,result,primitives,__init__}.py`, `charts/__init__.py`, `tests/charts/test_base.py`. Modify `pyproject.toml`.

**Interfaces:** `create_chart(data, chart_type, *, x, y=None, metric=None, metrics=None, **options) -> ChartResult`. Expose line, bar, scatter, histogram and box. Return figure, plotted data, metadata, warnings, show and output methods.

- [x] Write `test_grid_and_legend` asserting nine panels, 36 series and four legend labels, and `test_aliases` asserting identical traces without mutating metric/value columns. Check sparse grids, invalid combinations, grouping, histogram edges, box samples, titles and escaping.
- [x] Run `python -m pytest tests/charts/test_base.py` and confirm missing chart API.
- [x] Normalize roles and panel ordering once. Render primitive traces and shared layout, then implement `to_html()`, `to_png()`, `to_json()` and `show()` with lazy imports.
- [x] Run the same tests and confirm they pass. Inspect real images at final integration.
- [x] Commit the base and its tests.

### Task 2: Presets, data preparation and discovery

**Files:** Create `charts/{presets,catalog,runs}.py`, `api/charts.py`, `tests/charts/test_runs.py`. Modify the package, API and charts exports.

**Interfaces:** Presets consume prepared frames and call the standard primitives. `ml.chart(run_id, name=None, *, project=None, **options) -> ChartResult` and `ml.list_charts(run_id, *, project=None) -> dict` share a catalog.

- [x] Add `test_learning_curve` for the 75% and 100% walkthrough, validation means 0.359866 and 0.363880 and test 0.479132 only at 100%. Cover point filtering, trial direction and ties, all task defaults, unsafe segment labels and missing outputs.
- [x] Run `python -m pytest tests/charts/test_runs.py` and confirm the missing application entry points.
- [x] Resolve descriptors and saved policy, validate evidence, prepare only needed columns and send them through the presets. Keep discovery independent of plotting packages.
- [x] Re-run the tests and compare selected points against saved evidence.
- [x] Commit the catalog, run readers, preset functions and tests.

### Task 3: Agent CLI, local files and end-to-end verification

**Files:** Create `cli/charts.py`, `tests/charts/test_cli.py` and `docs/charts.md`. Modify `cli/commands.py`, `README.md`, `skills/ml-results/SKILL.md` and CI.

**Interfaces:** `ml chart [RUN_ID] [NAME] --json`, `--list`, `table --table NAME`, `--data FILE`, `--format png|html` with both by default. Return absolute file paths and warnings.

- [x] Add tests for local CSV and Parquet mappings, discovery, structured failures, missing image backend, independent exports and read-only run rendering.
- [x] Run `python -m pytest tests/charts/test_cli.py` and confirm the command is missing.
- [x] Wire argparse to the public implementation, publish files atomically, document usage and exercise the optional dependencies in CI.
- [x] Verify `python -W error -m pytest tests/charts`, the installed wheel and regression suite. Run all nine synthetic tasks outside the checkout, export both formats, inspect representative PNGs and verify self-contained HTML with no external script dependency.
- [x] Commit integration and verify the branch diff against `origin/main`.

# The Leaderboard Blocks And The Scoring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A leaderboard file can say, in separate blocks, which rows every entry is scored on, which metrics are measured and what an entry must pass. A config of that folder says nothing about how it is measured, and every entry gets the same comparison key.

**Architecture:** A file with a `metrics` block is parsed by a new strict model, `Board`, which also gives the plain `LeaderboardSpec` of today (`compare: test_rows`, `checks` from the gates). So the ledger, the standings, `rules.judge`, the dashboard and W&B read it without a change. `Project` merges the metrics and the objective of the board into the config document before the schema checks it, and puts a `BoardSpec` in the request, which travels in the plan. The worker replaces the scoring batch of the dataset with one built on the board's rows, in the board's key order, so the plan, the scoring evidence and the tasks work as today. One pure function, `score_entry`, computes the metrics on the rows that count.

**Tech Stack:** Python 3.11, pydantic, DuckDB, pandas, pytest. Run tests with `.venv/bin/python -m pytest`.

**Spec:** `docs/superpowers/specs/2026-12-29-leaderboard-segments-design.md`, section "Steps", step 2. Step 1 is built and merged (`docs/superpowers/plans/2026-12-31-leaderboard-file-in-its-folder.md`). Step 3 gets its own plan: scoring the segments, their tables, `ml segments`, the views, the gates on a segment, the W&B record and the page.

## Global Constraints

- A file without a `metrics` block is the old shape. It gives the same numbers, the same comparison keys and the same error messages as today. Task 1 pins them before any change.
- A file with a `metrics` block has only these keys: `name`, `version`, `reference`, `budget`, `dataset`, `metrics`, `segments`, `gates`, `tie_within`, `notes`. A file with keys of both shapes is refused, naming them.
- `dataset` and `metrics` are fixed with the version. `segments`, `gates`, `tie_within` and `notes` can change at any time, so they stay out of every fingerprint and of the comparison key.
- The scoring starts from a table of predictions by row key. `score_entry` does not ask how the table was made and needs no model config.
- A finished run never changes. A run is saved and registered whether it passes the gates or not, and there is no way to pass over a gate.
- Read only the columns that the conditions name, one partition at a time. A leaderboard dataset can have millions of rows.
- Nothing under `src/machine_learning_lib/pipeline/` or `src/machine_learning_lib/artifacts/` changes.
- The repository is public. Tests use small made-up rows and the bucket name `example`.
- In this step `segments` and a gate with a `segment` are read and checked, and not scored. Step 3 adds `segments` to `BoardSpec` (with a default, so plans of this step still load), a `segments` table to the `Report` of `score_entry`, the columns of the segments to the scoring batch, and the answer of a gate on a segment. Nothing here may close those doors: the predictions table of a run holds every row of the partition, also the rows that `metrics.where` leaves out.
- Every existing test stays green. Run the whole suite with `.venv/bin/python -W error -m pytest -q tests` before the step is called done.

## Review Focus

1. **The same rows from another file, in another order.** A config with a time split orders its test rows by date, and the leaderboard orders them by key. Both must get the same two fingerprints and the same key. Test in Task 6.
2. **An answer stored with another type.** 0 and 1 in the file, for a binary model whose classes are false and true, fails today in the class metrics ("Target outside the declared probability class axis"). `board_rows` types the answer. Test in Task 4.
3. **A missing value in a column that `metrics.where` reads.** That row does not count, as with `trainer.filters.eval` today, and the report says how many rows count. Test in Task 4.
4. **`evaluation` or `trainer.strategy` inherited from a parent config.** Refused too, and the error names the parent file. Test in Task 5.
5. **Cross-validation under a leaderboard with blocks.** The validation rows of a fold are the model's own rows and may lack the columns of `where`. They get the leaderboard's metrics on all their rows. Only the scoring batch goes through `where`. Test in Task 6.

Two more have a test: the reference config scored on validation, which today stops in `freeze` (Task 6), and a SageMaker job that cannot read the rows of the leaderboard (Task 7).

## The seam for ml evaluate

The package session builds `ml evaluate` on these three. They are final when Task 4 is merged.

```python
# src/machine_learning_lib/types/requests.py
@dataclass(frozen=True)
class BoardSpec:
    name: str
    version: int
    uri: str                           # the Parquet file: an absolute path, or an s3:// address
    key: tuple[str, ...]
    label: str                         # the column with the answer
    label_dtype: Literal["bool", "int", "float"]
    primary: str
    test: str                          # the condition of the test rows
    validation: str | None = None      # None when the dataset has no validation rows
    where: str | None = None           # the rows that count for the metrics. None counts all
    tie_break: tuple[str, ...] = ()
    auxiliary: tuple[str, ...] = ()

    @property
    def metrics(self) -> tuple[str, ...]: ...   # primary, tie-break, auxiliary

# src/machine_learning_lib/evaluation/entry.py
def board_rows(board: BoardSpec, split: Literal["test", "validation"], *, columns: Sequence[str] | None = None) -> pd.DataFrame: ...
def score_entry(
    board: BoardSpec, rows: pd.DataFrame, predictions: pd.DataFrame | Predictions, *,
    registry: Registry | None = None, positive_class: int | str | None = None, threshold=SELECT,
) -> Report: ...
```

- `open_project(folder).scoring_board(problem)` gives the `BoardSpec` of a folder, or `None` when its file has the old shape (Task 5). `ResolvedRequest.board` holds it and `plan["board"]` is its JSON.
- `board_rows` returns the rows of one partition, indexed by the row key and sorted by it. The key columns stay as columns too. `columns=None` gives every column of the table, so also the inputs of a model. A list gives the key, the answer, the columns that `where` reads and the named ones. `columns=()` is what the scoring needs.
- `score_entry` takes a predictions table indexed by the row key, with the fields that the metrics read (`value` for a forecast), in any row order. It refuses other keys than those of `rows` with both counts. It returns the library's `Report`: `scalars` by metric name in the order of `board.metrics`, `undefined` with a reason, and `counts` with `rows` (the rows of the partition) and `counted_rows` (the rows of `where`). It reads and writes nothing. Step 3 adds `tables["segments"]`.
- Two things differ from the proposal. `BoardSpec` has `label_dtype` and the metric names, because the scoring needs both. `score_entry` takes `threshold`, because a replay passes the saved threshold of `recall_at_1pct_fpr` through `LocalTaskContext.evaluate` today.
- A task that hands the scoring batch to `ctx.evaluate` gets `score_entry` (Task 6). The run is then saved and ranked by the code of today.

---

### Task 1: Pin what a file of the old shape gives today

**Files:**
- Test: `tests/project/test_leaderboard_blocks.py` (new)

**Interfaces:** Produces, for the tests of the later tasks: `ROWS`, `OLD`, `config(name, **extra)`, `write(root, name, body)`, the fixture `shop`, `scored(root, model, task="train") -> (plan, result, evidence)` and `key_of(plan)`.

- [ ] **Step 1: Write the test.** It runs in this process, with no worker and no result store, so it takes about a second.
```python
"""A leaderboard file with blocks says how every config of its folder is measured."""

import json
import os

import pandas as pd
import pytest
import yaml

from machine_learning_lib.backends.execution import execute_task
from machine_learning_lib.backends.planning import bind_board, task_dataset
from machine_learning_lib.config import open_project
from machine_learning_lib.ranking import Reference

SETTINGS = "project_name: shop\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
# Two rows to train on, three of validation and six of test. low and even are finished forecasts.
ROWS = pd.DataFrame(
    {
        "row_id": ["a1", "a2", "v1", "v2", "v3", "t1", "t2", "t3", "t4", "t5", "t6"],
        "part": ["train"] * 2 + ["validation"] * 3 + ["test"] * 6,
        "units": [1.0, 1.0, 2.0, 4.0, 0.0, 4.0, 0.0, 6.0, 10.0, 2.0, 0.0],
        "low": [1.0, 1.0, 1.0, 3.0, 0.0, 3.0, 0.0, 5.0, 8.0, 9.0, 0.0],
        "even": [1.0, 1.0, 2.0, 4.0, 0.0, 6.0, 0.0, 4.0, 10.0, 2.0, 0.0],
        "stock": [1, 1, 1, 1, 1, 5, 5, 5, 5, 0, 5],
    }
)
SOURCE = {"uri": "rows.parquet", "train": "part == 'train'", "validation": "part == 'validation'", "test": "part == 'test'"}
OLD = {"trainer": {"seed": 1, "strategy": {"optimize": "rmse"}}, "evaluation": {"metrics": [{"name": "rmse"}, {"name": "mae"}]}}

def config(name, **extra):
    """A config that gives the column of its name as the forecast."""
    dataset = {"source": dict(SOURCE), "key": ["row_id"], "features": [name]}
    dataset["label"] = {"definition": "units", "dtype": "float"}
    body = {"model_name": name, "profile": "local", "problem": "regression", "dataset": dataset}
    return {**body, "pipeline": {"estimator": {"name": "finished_forecast"}}, "trainer": {"seed": 1}, **extra}

def write(root, name, body):
    path = root / (name if name.endswith(".yaml") else f"configs/{name}.yaml")
    path.write_text(yaml.safe_dump(body))

@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.delenv("ML_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    root = tmp_path / "shop"
    (root / "configs").mkdir(parents=True)
    (root / "mlproject.yaml").write_text(SETTINGS)
    ROWS.to_parquet(root / "rows.parquet", index=False)
    return root

def scored(root, model, task="train"):
    """Plan and run one config in this process: its plan, its result and its scoring evidence."""
    project = open_project(root)
    resolution = project.plan(model, request_id=model, task=task)
    data = task_dataset(project, resolution.request)
    plan = resolution.execution_plan(data)
    bind_board(project, resolution, plan, None, None)
    result, evidence = execute_task(project, resolution.request, data, plan)
    return plan, result, evidence

def key_of(plan):
    return Reference.model_validate_json(json.dumps(plan["ranking_reference"])).comparability_key

def test_a_file_of_the_old_shape_gives_what_it_gave_before(shop):
    board = {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"}
    write(shop, "leaderboard.yaml", {**board, "checks": {"mae": {"max": 1.0}}})
    write(shop, "low", config("low", **OLD))
    plan, result, evidence = scored(shop, "low")
    # Six test rows. The errors of low are 1, 0, 1, 2, 7 and 0.
    assert result.metrics == {"test/rmse": pytest.approx((55 / 6) ** 0.5), "test/mae": pytest.approx(11 / 6)}
    assert result.diagnostics["counts"] == {"rows": 6}
    assert plan.get("board") is None and "scored_keys" not in plan
    found = plan["fingerprints"]
    assert found["evaluation"] == "0bbf5e222232f3c7c6ec83b77843df6c7a09119abc05614756ddc7328c4e6959"
    assert found["scoring"] == "1edcef7a09c80cf6703de8aecbd539e79f959102832f0d932e90b368d8d62274"
    assert found["recipe"] == "a5dbf558c6d8182553bf6482ff08f8abf72b9028788927e4cc977fe21c6f0e8a"
    assert evidence == (found["scoring"],)
    assert key_of(plan) == "65ec390d1acb2fc3f30989c2d7feef6e9f6d73a8c0c78e2bf07b04a2c5333632"
```
- [ ] **Step 2: Run it.** Run: `.venv/bin/python -m pytest tests/project/test_leaderboard_blocks.py -q`. Expected: 1 passed, now, because it describes the code of today. The four values were computed with step 1 merged, at commit `1be3e93`. If one differs before any change, stop and report it. From here on this test must pass after every task.
- [ ] **Step 3: Commit** with the message `Pin what a leaderboard file of the old shape gives`.

### Task 2: `bias`, `wape`, and a metric with no better side

**Files:**
- Modify: `src/machine_learning_lib/evaluation/metrics.py`, `src/machine_learning_lib/evaluation/definitions.py` (`Metric`)
- Modify: `src/machine_learning_lib/registry/_validation.py` (`check_export`, the metric branch)
- Modify: `src/machine_learning_lib/config/_resolve.py` (`Selection.scores`, the line `produced = {entry.name: entry.options["direction"]}`)
- Test: `tests/evaluation/test_metrics.py`

**Interfaces:**
- Produces: `@register.metric(name, input=..., unit=...)` may leave `direction` out. Then `Metric.direction` and the `direction` of its definition are `None`. A given direction must still be `min` or `max`.
- Produces: `metrics.bias(actual, predicted) -> float`, registered as `bias` with `input="value"`, `unit="fraction"` and no direction. `metrics.wape(actual, predicted) -> float`, registered as `wape` with `input="value"`, `direction="min"`, `unit="fraction"`.

- [ ] **Step 1: Write the failing tests** at the end of `tests/evaluation/test_metrics.py`.
```python
def test_bias_and_wape_by_hand():
    from machine_learning_lib.evaluation import metrics

    actual, forecast = pd.Series([4.0, 0.0, 6.0, 10.0]), pd.Series([3.0, 0.0, 5.0, 8.0])
    assert metrics.bias(actual, forecast) == pytest.approx(16 / 20 - 1)
    assert metrics.wape(actual, forecast) == pytest.approx(4 / 20)
    found = metric_definitions(_specs("bias", "wape"), Registry())
    assert found["bias"] == {"component": "bias", "inputs": ["value"], "direction": None, "unit": "fraction", "version": 1}
    assert found["wape"]["direction"] == "min"

@pytest.mark.parametrize("name", ["bias", "wape"])
def test_bias_and_wape_need_rows_and_an_answer_that_adds_up(name):
    from machine_learning_lib.evaluation import metrics

    keys = pd.Index(["a", "b"])
    batch = Batch(pd.DataFrame(index=keys), pd.Series([0.0, 0.0], index=keys))
    report = evaluate(batch, Predictions(pd.DataFrame({"value": [1.0, 2.0]}, index=keys)), _specs(name, "mae"))
    assert report.undefined == {name: "the answer adds up to zero"} and list(report.scalars) == ["mae"]
    with pytest.raises(metrics.UndefinedMetric, match="no rows"):
        getattr(metrics, name)(pd.Series([], dtype=float), pd.Series([], dtype=float))
```
- [ ] **Step 2: Run them to see them fail.** Run: `.venv/bin/python -m pytest tests/evaluation/test_metrics.py -q -k bias`. Expected: FAIL with `module 'machine_learning_lib.evaluation.metrics' has no attribute 'bias'` and `unknown evaluation 'bias'`.
- [ ] **Step 3: Implement.**
  - `bias`: the sum of the forecast over the sum of the answer, minus 1. `wape`: the sum of the absolute errors over the sum of the answer. Both read their inputs through `_regression`, and raise `UndefinedMetric("no rows")` for no rows and `UndefinedMetric("the answer adds up to zero")` for a zero sum.
  - Neither takes `sample_weight`. A config of the old shape that sets `evaluation.weight_by` then gets the message of today, "Does not support scoring weights".
  - `bias` reads `value` only. One name is one function with one `input` (`registry/catalog.py` refuses a second export with the same name), so the `probability` of a binary model is left for later.
  - Three places assume a direction today. `check_export` accepts a missing `direction`. `Metric.direction` becomes `Direction | None`, and `from_function` reads `options.get("direction")`. `Selection.scores` reads `entry.options.get("direction")`. Its existing check then refuses such a metric as objective or tie-break ("This score is only shown. It has no better side").
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/evaluation tests/project/test_registry.py tests/project/test_forecast_board.py tests/project/test_leaderboard_blocks.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Measure bias and wape, and let a metric have no better side`.

### Task 3: The file with blocks

**Files:**
- Create: `src/machine_learning_lib/ranking/board.py`, exported from `src/machine_learning_lib/ranking/__init__.py`
- Modify: `src/machine_learning_lib/data/expressions.py` (`_parse`)
- Modify: `src/machine_learning_lib/backends/planning.py` (`board_spec`, its two `LeaderboardSpec.model_validate` calls)
- Modify: `src/machine_learning_lib/dashboard/boards.py` (`_board`, the line `spec = LeaderboardSpec.model_validate(rules) if current else None`)
- Test: `tests/ranking/test_board_file.py` (new), `tests/data/test_expressions.py`, `tests/dashboard/test_dashboard.py`

**Interfaces:**
- Produces: `Board`, a strict frozen pydantic model of the new shape, with `Board.names -> tuple[str, ...]` (primary, tie-break, auxiliary), `Board.gates: tuple[Gate, ...]` (`metric`, `segment`, `min`, `max`) and `Board.spec -> LeaderboardSpec`.
- Produces: `leaderboard_spec(data: dict) -> LeaderboardSpec` for a file of either shape, and `read_blocks(data: dict) -> Board | None`, which is `None` for the old shape.
- Produces: a column of type BOOLEAN alone is a condition, the same as `column == True`.

- [ ] **Step 1: Write the failing tests.** In `tests/ranking/test_board_file.py`:
```python
"""A leaderboard file with a metrics block, and the plain rules that the ranking reads from it."""

import pytest

from machine_learning_lib.ranking import LeaderboardSpec, leaderboard_spec, read_blocks

FILE = {
    "name": "units", "version": 4, "reference": "production",
    "budget": {"backend": "any", "seconds_per_run": 1800},
    "dataset": {"source": {"uri": "rows.parquet", "test": "part == 'test'"}},
    "metrics": {"where": "stock > 0", "primary": "rmse", "tie_break": ["mae"], "auxiliary": ["bias", "wape"]},
    "segments": {"empty_shelf": "stock <= 0"},
    "gates": [{"metric": "bias", "min": -0.1, "max": 0.1}, {"metric": "bias", "segment": "empty_shelf", "max": 0.5}],
    "tie_within": 0.01, "notes": "Read me first.",
}
OLD = {"name": "units", "version": 1, "reference": "mae", "vary": ["trainer.seed"], "checks": {"r2": {"min": 0.5}}}

def test_a_file_with_blocks_is_also_the_plain_rules_of_today():
    plain = {k: FILE[k] for k in ("name", "version", "reference", "budget", "tie_within", "notes")}
    plain.update(compare="test_rows", checks={"bias": {"min": -0.1, "max": 0.1}})
    assert leaderboard_spec(FILE) == LeaderboardSpec.model_validate(plain)
    board = read_blocks(FILE)
    assert board.spec == leaderboard_spec(FILE) and board.names == ("rmse", "mae", "bias", "wape")
    assert [gate.segment for gate in board.gates] == [None, "empty_shelf"]
    # A file without a metrics block is read as before, and it cannot have the new blocks.
    assert leaderboard_spec(OLD) == LeaderboardSpec.model_validate(OLD) and read_blocks(OLD) is None
    with pytest.raises(ValueError, match="gates.*metrics"):
        leaderboard_spec({**OLD, "gates": [{"metric": "r2", "max": 1.0}]})

@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"checks": {"bias": {"max": 1.0}}, "compare": "recipe"}, r"checks.*compare"),
        ({"vary": ["trainer.seed"]}, "vary"),
        ({"gates": [{"metric": "r2", "max": 1.0}]}, "r2"),
        ({"gates": [{"metric": "bias", "segment": "north", "max": 1.0}]}, "north"),
        ({"gates": [{"metric": "bias"}]}, "min, max or both"),
        ({"gates": [{"metric": "bias", "max": 1.0}, {"metric": "bias", "min": 0.0}]}, "two gates"),
        ({"metrics": {"primary": "rmse", "auxiliary": ["rmse"]}, "gates": []}, "rmse"),
    ],
)
def test_what_a_file_with_blocks_refuses(change, message):
    with pytest.raises(ValueError, match=message):
        leaderboard_spec({**FILE, **change})
```

In `tests/data/test_expressions.py`, add `frame["promo"] = pd.array([True, False, None, True, False], dtype="boolean")` to the `rows` fixture and three cases to `test_duckdb_frame_parity`: `("promo", [True, False, None, True, False])`, `("not promo", [False, True, None, False, True])` and `("promo and stock > 0", [True, False, None, False, False])`. The case `"visits"` of `test_invalid_conditions` stays: a column that is not true or false is still no condition.

In `tests/dashboard/test_dashboard.py`, after `test_the_page_shows_failed_checks_and_ties`:
```python
def test_the_page_reads_a_file_with_blocks_as_its_checks(client, add):
    for run_id, value, r2 in (("fails", 1.0, 0.1), ("passes", 2.0, 0.6)):
        add(run_id, value, metrics={"test/r2": r2})
    blocks = {"name": "units", "version": 1, "reference": "base", "dataset": {"source": {"uri": "rows.parquet"}}}
    blocks.update(metrics={"primary": "units_mae", "auxiliary": ["r2"]}, segments={"north": "region == 'north'"})
    blocks["gates"] = [{"metric": "r2", "min": 0.5}, {"metric": "r2", "segment": "north", "min": 0.4}]
    (board,) = boards(client, rules={"units": blocks})
    assert board["rules"] == {"checks": {"r2": {"min": 0.5}}}
    assert {run["id"]: run["failed_checks"] for run in board["runs"]} == {"fails": ["r2"], "passes": []}
```
- [ ] **Step 2: Run them to see them fail.** Run: `.venv/bin/python -m pytest tests/ranking/test_board_file.py tests/data/test_expressions.py tests/dashboard/test_dashboard.py -q`. Expected: `cannot import name 'leaderboard_spec'`, `Expected a comparison, got 'promo'` and, in the dashboard test, a pydantic error on `dataset` ("Extra inputs are not permitted").
- [ ] **Step 3: Implement.**
  - `Board` has `name`, `version`, `reference`, `budget: Budget`, `dataset` (`source` with `uri`, `test`, `validation`; `key`; `label` with the two keys of a config's label, `definition` and `dtype`), `metrics` (`where`, `primary`, `tie_break`, `auxiliary`), `segments: dict[str, str]`, `gates`, `tie_within`, `notes`. Every model forbids other keys, as `LeaderboardSpec` does.
  - Checked here, without opening the dataset and without a registry, because the dashboard parses the file too: the three metric lists share no name. A gate names a metric of the file and, if it has one, a segment of the file. A gate needs `min`, `max` or both ("A gate needs min, max or both"). There is one gate for each pair of metric and segment (the message says "two gates").
  - `Board.spec` is `LeaderboardSpec(name, version, reference, budget, compare="test_rows", checks, tie_within, notes)`, where `checks` holds the gates that have no segment. The frozen `Reference` therefore has the fields of today, so `ranking_boards` needs no new store version and an older checkout still opens the same database.
  - `leaderboard_spec`: with `metrics`, any of `checks`, `compare`, `vary` is refused by name ("A leaderboard file with a metrics block cannot have: ['checks', 'compare']"), and the rest goes through `Board`. Without `metrics`, any of `dataset`, `segments`, `gates` is refused by name, with the hint to add a `metrics` block. Otherwise it is `LeaderboardSpec.model_validate(data)`, exactly as today.
  - `board.py` imports only from `ranking/policy.py` and `ranking/rules.py`. `config/project.py` will import it inside a method (Task 5), because `ranking` already imports `tasks`, which imports `config`.
  - `_parse` in `data/expressions.py`: a bare name of a BOOLEAN column becomes `Comparison(column, ast.Eq, (True,))`. Any other bare name keeps the error of today. The spec asks for it ("A true or false column alone is a valid condition"), and the segments of a real file use such a column.
  - `board_spec` and the dashboard's `_board` call `leaderboard_spec` where they call `LeaderboardSpec.model_validate`.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/ranking tests/data/test_expressions.py tests/dashboard tests/project -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Read a leaderboard file with dataset, metrics, segments and gates`.

### Task 4: The rows of a leaderboard and the one scoring

**Files:**
- Modify: `src/machine_learning_lib/types/requests.py` (`BoardSpec`, `ResolvedRequest.board`), `src/machine_learning_lib/types/__init__.py`
- Create: `src/machine_learning_lib/evaluation/entry.py`
- Modify: `src/machine_learning_lib/evaluation/__init__.py` (export `board_rows`, `score_entry`)
- Test: `tests/evaluation/test_entry.py` (new)

**Interfaces:**
- Produces: `BoardSpec`, `board_rows` and `score_entry` as in "The seam for ml evaluate". `ResolvedRequest.board: BoardSpec | None = None` is the last field.
- Produces: `board_schema(uri: str) -> dict[str, str]`, the columns of the file with their DuckDB types, and `where_columns(where: str | None, frame: pd.DataFrame | None) -> list[str]`, the sorted names that the condition reads (`[]` without one).

- [ ] **Step 1: Write the failing tests** in `tests/evaluation/test_entry.py`.
```python
"""The rows of a leaderboard, and the one scoring of a table of predictions on them."""

from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib import Predictions
from machine_learning_lib.evaluation import board_rows, score_entry
from machine_learning_lib.types import BoardSpec

# The answer is stored as whole numbers. t2 has no stock on record and t4 has none left.
ROWS = pd.DataFrame(
    {
        "row_id": ["t3", "t1", "t2", "t4", "v1", "a1"],
        "part": ["test"] * 4 + ["validation", "train"],
        "units": [6, 4, 0, 10, 2, 1],
        "stock": [5.0, 5.0, None, 0.0, 1.0, 1.0],
        "price": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    }
)
FORECAST = pd.DataFrame({"value": [0.0, 5.0, 9.0, 3.0]}, index=pd.Index(["t4", "t3", "t2", "t1"], name="row_id"))

@pytest.fixture
def board(tmp_path):
    ROWS.to_parquet(tmp_path / "rows.parquet", index=False)
    return BoardSpec(
        name="units", version=1, uri=str(tmp_path / "rows.parquet"), key=("row_id",), label="units",
        label_dtype="float", primary="rmse", test="part == 'test'", validation="part == 'validation'",
        where="stock > 0", auxiliary=("bias", "wape"),
    )

def test_the_rows_of_a_partition_come_in_key_order_with_a_typed_answer(board, tmp_path):
    rows = board_rows(board, "test", columns=())
    assert rows.index.tolist() == ["t1", "t2", "t3", "t4"] and rows.index.name == "row_id"
    assert set(rows.columns) == {"row_id", "units", "stock"} and rows["units"].dtype == "float64"
    assert set(board_rows(board, "test").columns) == set(ROWS.columns)
    assert board_rows(board, "validation", columns=["price"])["price"].tolist() == [5.0]
    ROWS.assign(units=[1, 0, 1, 0, 1, 0]).to_parquet(tmp_path / "sold.parquet", index=False)
    sold = replace(board, uri=str(tmp_path / "sold.parquet"), label_dtype="bool")
    assert board_rows(sold, "test", columns=())["units"].tolist() == [False, True, True, False]

def test_what_the_rows_refuse(board, tmp_path):
    with pytest.raises(ValueError, match="validation"):
        board_rows(replace(board, validation=None), "validation")
    for change, message in (({"where": "shelf > 0"}, "shelf"), ({"test": "part == 'later'"}, "no test rows")):
        with pytest.raises(ValueError, match=message):
            board_rows(replace(board, **change), "test")
    ROWS.assign(units=[6, None, 0, 10, 2, 1]).to_parquet(tmp_path / "gap.parquet", index=False)
    with pytest.raises(ValueError, match="1 test rows without an answer"):
        board_rows(replace(board, uri=str(tmp_path / "gap.parquet")), "test")

def test_the_scores_count_the_rows_of_where(board):
    rows = board_rows(board, "test", columns=())
    # The table comes in another order. Only t1 and t3 count: 3 and 5 forecast for 4 and 6.
    report = score_entry(board, rows, FORECAST)
    assert report.scalars == {"rmse": pytest.approx(1.0), "bias": pytest.approx(-0.2), "wape": pytest.approx(0.2)}
    assert list(report.scalars) == ["rmse", "bias", "wape"] and report.counts == {"rows": 4, "counted_rows": 2}
    assert score_entry(board, rows, Predictions(FORECAST)).scalars == report.scalars
    assert score_entry(replace(board, where=None), rows, FORECAST).counts == {"rows": 4, "counted_rows": 4}
    none = score_entry(replace(board, where="stock > 99"), rows, FORECAST)
    assert none.scalars == {} and none.undefined == dict.fromkeys(("rmse", "bias", "wape"), "no rows")
    # Other keys than those of the rows are refused with both counts.
    with pytest.raises(ValueError, match="entry has 3 rows and the leaderboard has 4"):
        score_entry(board, rows, FORECAST.drop("t4"))
    with pytest.raises(ValueError, match="entry has 4 rows and the leaderboard has 4.*1 .*not on it"):
        score_entry(board, rows, FORECAST.rename(index={"t4": "t9"}))
```
- [ ] **Step 2: Run them to see them fail.** Run: `.venv/bin/python -m pytest tests/evaluation/test_entry.py -q`. Expected: FAIL with `cannot import name 'board_rows'`.
- [ ] **Step 3: Implement.**
  - `board_rows` opens the file with DuckDB and reads only the asked columns of the rows of one condition, as `data/sources.py` does (`parquet_relation`). An `s3://` address is downloaded once with `data.parquet.cached_file`. It binds the partition condition and `where` with `bind_condition`, and its errors say which one failed. It sets the key as the index with `drop=False`, as `data/dataset._read_rows` does, sorts by it, and types the answer with the rules of `data/dataset._typed_target`. It refuses: no condition for the partition, an unknown column, a null or repeated key, no rows ("The leaderboard units has no test rows") and rows without an answer ("1 test rows without an answer").
  - `score_entry`: a `DataFrame` of predictions becomes `Predictions(fields=...)`. A metric that reads the class matrix needs a `Predictions`. The key check comes first, and its message is `The entry has N rows and the leaderboard has M: A rows of the leaderboard have no prediction and B predictions are not on it`. Then it puts the predictions in the order of `rows`, evaluates `where` on `rows` (an unknown value does not count), slices both and calls the existing `evaluation.scoring.evaluate` with `ComponentSpec(name)` for each name of `board.metrics`. With no row that counts, every metric is undefined with "no rows". `counts` is `{"rows": len(rows), "counted_rows": ...}`. `rows` stays the number of the partition because `ranking/verification.py` compares it with the scored keys of the plan.
  - `where_columns` parses the condition against the types of the frame, with `evaluation/segments._schema`.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/evaluation tests/project/test_leaderboard_blocks.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Score a table of predictions on the rows of a leaderboard`.

### Task 5: Configs that say nothing about how they are measured

**Files:**
- Modify: `src/machine_learning_lib/config/project.py` (`Project.blocks`, `Project.board_uri`, `Project.scoring_board`, `Project._template`, `Project.plan`)
- Test: `tests/project/test_leaderboard_blocks.py`

**Interfaces:**
- Produces: `Project.blocks(name: str | None = None) -> Board | None`, the parsed file of the folder (or the shared file of that name) when it has the new shape. Errors become `ConfigError` with the path of the file.
- Produces: `Project.board_uri(model: str) -> str | None`, the S3 address that the leaderboard of a config names, as `s3_source` does for the config.
- Produces: `Project.scoring_board(problem: str, *, name: str | None = None, files: Mapping | None = None) -> BoardSpec | None`.
- `Project.plan` returns a request with `board` set, with `evaluation` and `trainer` taken from the board, and with the outputs `predictions` and `training_history` on.

- [ ] **Step 1: Write the failing tests.** Add `from machine_learning_lib.config import ConfigError` and `from machine_learning_lib.types import BoardSpec` to the imports.
```python
BOARD = {
    "name": "units", "version": 1, "reference": "even",
    "dataset": {
        "source": {"uri": "rows.parquet", "test": "part == 'test'", "validation": "part == 'validation'"},
        "key": ["row_id"], "label": {"definition": "units", "dtype": "float"},
    },
    "metrics": {"where": "stock > 0", "primary": "rmse", "auxiliary": ["bias", "wape"]},
    "segments": {"empty_shelf": "stock <= 0"},
    "gates": [{"metric": "bias", "min": -0.1, "max": 0.1}, {"metric": "bias", "segment": "empty_shelf", "min": -0.5, "max": 0.5}],
    "tie_within": 0.01,
}

@pytest.fixture
def blocks(shop):
    write(shop, "leaderboard.yaml", BOARD)
    for name in ("low", "even"):
        write(shop, name, config(name))
    return shop

def test_a_config_takes_its_metrics_from_the_leaderboard(blocks):
    resolution = open_project(blocks).plan("low")
    request = resolution.request
    assert [metric.name for metric in request.evaluation] == ["rmse", "bias", "wape"]
    assert (request.trainer.optimize, request.trainer.direction, request.trainer.tie_break) == ("rmse", "min", ())
    assert request.board == BoardSpec(
        name="units", version=1, uri=str((blocks / "rows.parquet").resolve()), key=("row_id",), label="units",
        label_dtype="float", primary="rmse", test="part == 'test'", validation="part == 'validation'",
        where="stock > 0", auxiliary=("bias", "wape"),
    )
    assert resolution.sources["evaluation.metrics.1.name"].name == "leaderboard.yaml"
    assert request.options.outputs["predictions"] is True
    assert request.options.outputs["training_history"] == "selected"

def test_a_config_cannot_say_how_it_is_measured_not_even_through_a_parent(blocks):
    for extra, key in ((OLD, "trainer.strategy"), ({"evaluation": OLD["evaluation"]}, "evaluation")):
        write(blocks, "low", config("low", **extra))
        with pytest.raises(ConfigError, match=f"{key}.*leaderboard units"):
            open_project(blocks).plan("low")
    write(blocks, "base", config("low", **OLD))
    write(blocks, "child", {"extends": "base.yaml", "model_name": "child", "profile": "local"})
    with pytest.raises(ConfigError, match=r"base\.yaml.*leaderboard units"):
        open_project(blocks).plan("child")

@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"metrics": {"primary": "bias"}, "gates": []}, "metrics.primary.*no better side"),
        ({"metrics": {"primary": "rmse", "auxiliary": ["unit_forecast"]}, "gates": []}, "metrics.auxiliary.*unit_forecast"),
        ({"metrics": {"primary": "rmse", "auxiliary": ["biass"]}, "gates": []}, "metrics.auxiliary.*biass"),
        ({"metrics": {**BOARD["metrics"], "where": "shelf > 0"}}, "metrics.where.*shelf"),
        ({"segments": {"empty_shelf": "stock <= 'none'"}}, "segments.empty_shelf"),
        ({"dataset": {"source": {"uri": "rows.parquet"}}}, "dataset.key"),
    ],
)
def test_the_file_is_checked_against_its_dataset_and_the_registry(blocks, change, message):
    write(blocks, "leaderboard.yaml", {**BOARD, **change})
    with pytest.raises(ConfigError, match=message):
        open_project(blocks).plan("low")
```
- [ ] **Step 2: Run them to see them fail.** Run: `.venv/bin/python -m pytest tests/project/test_leaderboard_blocks.py -q`. Expected: the new tests fail with `trainer.strategy = '<missing>': Field required` or with no error raised. The test of Task 1 passes.
- [ ] **Step 3: Implement.**
  - `_template`: right after `doc = self._document(model)`, so before both of its `doc.validate(Template)`, look for the blocks of the config's leaderboard (the folder's file, or the shared file that the raw `leaderboard.name` names). With blocks, a `trainer.strategy`, an `evaluation` or the old `dataset.scoring_weight_column` in `doc.data` raises `doc.error(key, value, f"The leaderboard {name} sets the metrics and the objective. Remove {key}")`. Check `trainer.strategy` first. `doc.error` already names the file that the value came from, also a parent. Then `doc.merge(doc.data, patch, path_of_the_board)` with `{"trainer": {"strategy": {"optimize": primary, "tie_break": [...]}}, "evaluation": {"metrics": [{"name": n}, ...]}}`. The schema stays strict and `trainer.strategy` stays required, so no fingerprint of a config of the old shape changes.
  - `scoring_board`: resolve `uri` against the folder of the model, or take the local copy of an S3 address from `files`, or else `cached_file`, as `_template` does for a config. Left out, `key`, `label`, `test` and `validation` come from `data.saved.prepared_section(path, None, problem)`. Rows that are not prepared need them in the file (`dataset.key = '<missing>'`). `label.definition` must be one column in this step. Check against `board_schema` that `test`, `validation`, `where` and every segment compile, and against the registry that every metric is a plain metric that reads no `context.` column, and that the primary and the tie-breaks have a direction ("This metric has no better side, so it cannot decide a ranking"). Each error is `ConfigError(f"{path}: {block} = {value!r}: {reason}")`.
  - `plan`: call `scoring_board(template.problem, name=..., files=files)` right after `_template` and before `Selection.scores`, so that its errors come first and name the block of the leaderboard file. Pass the result as `board=` to `ResolvedRequest`, for a config with `leaderboard: {enabled: false}` too. With a board, replace the options: `predictions` is `True`, and `training_history` keeps a value that is set and is `"selected"` otherwise, except for the task `evaluate`, which fits nothing. An estimator that gives no history reports `unavailable`, as today.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/project tests/ranking -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Take the metrics and the objective of a config from its leaderboard`.

### Task 6: Score every entry on the rows of the leaderboard

**Files:**
- Modify: `src/machine_learning_lib/backends/planning.py` (`task_dataset`, new `on_board`, `bind_board`)
- Modify: `src/machine_learning_lib/config/_identity.py` (`Resolution._body`, `fingerprints`, `execution_plan`)
- Modify: `src/machine_learning_lib/ranking/policy.py` (`scoring_fingerprint`), `src/machine_learning_lib/tasks/context.py` (`LocalTaskContext.evaluate`)
- Modify: `src/machine_learning_lib/backends/local.py` (`_download`, `dispatch`), `src/machine_learning_lib/backends/worker.py` (`_execute`)
- Test: `tests/project/test_leaderboard_blocks.py`

**Interfaces:**
- Produces: `on_board(dataset, request) -> Dataset | FoldDataset`. `task_dataset` returns its result, so the three callers get it: `backends/worker.py`, `backends/cloud/worker.py` and the reference plan of `bind_board`.
- Produces in the plan of a board: `board`, `scored_keys` (the keys of the test rows in the board's order), `board_uri` (the S3 address, when the file names one).

- [ ] **Step 1: Write the failing tests.**
```python
DAYS = pd.to_datetime([f"2026-01-0{d}" for d in (1, 2, 3, 4, 5)] + [f"2026-02-0{d}" for d in (6, 5, 4, 3, 2, 1)]).date
RANKED = {"test/rmse": pytest.approx(1.2**0.5), "test/bias": pytest.approx(-0.2), "test/wape": pytest.approx(0.2)}

def prints(plan):
    return [plan["fingerprints"][name] for name in ("evaluation", "scoring")]

def test_another_file_in_another_order_is_the_same_entry(blocks):
    # low reads its own file, without the columns of the leaderboard, and orders its test rows by date.
    ROWS.drop(columns=["even", "stock"]).assign(day=DAYS).to_parquet(blocks / "low.parquet", index=False)
    body = config("low")
    body["dataset"]["source"] = {"uri": "low.parquet", "train": "part != 'test'", "test": "part == 'test'"}
    body["dataset"]["split"] = {"method": "time_based", "time_col": "day", "validation_start": "2026-01-03"}
    write(blocks, "low", body)
    low, result, evidence = scored(blocks, "low")
    even, _, _ = scored(blocks, "even")
    assert low["partitions"]["partitions"]["test"] == ["t6", "t5", "t4", "t3", "t2", "t1"]
    assert low["scored_keys"] == even["scored_keys"] == ["t1", "t2", "t3", "t4", "t5", "t6"]
    assert prints(low) == prints(even) and evidence == (prints(even)[1],) and key_of(low) == key_of(even)
    # Five rows count. low says 3, 0, 5, 8 and 0 for 4, 0, 6, 10 and 0. t5 has no stock.
    assert result.metrics == RANKED and result.diagnostics["counts"] == {"rows": 6, "counted_rows": 5}
    assert result.tables["predictions"].index.tolist() == ["t1", "t2", "t3", "t4", "t5", "t6"]

def test_what_the_two_fingerprints_cover(blocks):
    plain, _, _ = scored(blocks, "even")
    # The label of the config is not what is measured. The answer comes from the leaderboard.
    body = config("even")
    body["dataset"]["label"] = {"definition": "units * 1", "dtype": "float"}
    write(blocks, "even", body)
    relabelled, _, _ = scored(blocks, "even")
    assert prints(relabelled) == prints(plain)
    assert relabelled["fingerprints"]["recipe"] != plain["fingerprints"]["recipe"]
    # A column that where reads is part of the scored rows. Here t5 gets stock.
    ROWS.assign(stock=[1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5]).to_parquet(blocks / "rows.parquet", index=False)
    restocked, _, _ = scored(blocks, "even")
    assert prints(restocked)[0] == prints(plain)[0] and prints(restocked)[1] != prints(plain)[1]

def test_other_rows_than_those_of_the_leaderboard_are_refused(blocks):
    body = config("low")
    body["dataset"]["filters"] = ["row_id != 't6'"]
    write(blocks, "low", body)
    with pytest.raises(ValueError, match="low has 5 test rows and the leaderboard units has 6"):
        scored(blocks, "low")

def test_folds_get_the_metrics_on_their_own_rows(blocks):
    body = config("low", tasks={"cross_validation": {"folds": 2, "splitter": "random"}})
    body["dataset"]["source"] = {"uri": "rows.parquet", "train": "part != 'test'", "test": "part == 'test'"}
    write(blocks, "low", body)
    _, result, _ = scored(blocks, "low", task="cross_validation")
    assert {k: result.metrics[k] for k in RANKED} == RANKED and "validation/rmse" in result.metrics
    assert result.tables["folds"]["test_rows"].tolist() == [6, 6]
    assert result.diagnostics["folds"][0]["counts"] == {"rows": 6, "counted_rows": 5}

def test_a_run_on_the_validation_rows_is_not_reserved(blocks):
    # even is the reference of the leaderboard. Today freeze refuses its plan when it is not scored on test.
    write(blocks, "even", config("even", tasks={"train": {"score_on": "validation"}}))
    plan, result, evidence = scored(blocks, "even")
    assert set(result.metrics) == {"validation/rmse", "validation/bias", "validation/wape"}
    assert plan["log_to_leaderboard"] is False and "ranking_reference" not in plan
    assert plan["leaderboard"] == {"name": "units", "enabled": True, "version": 1}
    assert result.headline is None and evidence == ()
```
- [ ] **Step 2: Run them to see them fail.** Run: `.venv/bin/python -m pytest tests/project/test_leaderboard_blocks.py -q`. Expected: the five new tests fail: `KeyError: 'scored_keys'`, two fingerprints that differ, no `ValueError`, a score on all six rows, and `Expected a nonempty reference test population`.
- [ ] **Step 3: Implement.**
  - `on_board` does nothing without `request.board`. Else it takes the batch of `request.options.score_on` and `board_rows(board, split, columns=())`. Other key names than `board.key`, or other keys, are refused: `{model} has N {split} rows and the leaderboard {name} has M: A rows of the leaderboard are missing and B are not on it. Check dataset.filters, trainer.filters.eval and the {split} rows of the config`. The new batch has `X` and `inference_context` of the model in the order of the board's rows, `y` from the answer of the board, no weights, and as `context` the columns that `where` reads. It replaces `batches[split]` of a `Dataset` and `test` of a `FoldDataset`. The manifest stays the model's. A replay loads only the scoring batch (`score_only`) and goes the same way, with the `board` that `restore_request` reads from the saved plan.
  - `LocalTaskContext.evaluate`: with `request.board`, the batch that `scoring_data` returns goes to `score_entry`, with rows made of `batch.context` and `batch.y`, `positive_class` of the fitted schema and `**self._frozen_scoring`. Keep the check of `score_predictions` that the labels are among the fitted classes. Any other batch, such as the validation rows of a fold, is scored as today. The check of the objective stays.
  - Identity, in `config/_identity.py`. In `_body`, normalize `test`, `validation` and `where` of `body["board"]` with `_expression`. In `fingerprints`, delete `body["board"]["uri"]` next to `del data["uri"]`, and for a board build `policy` with `evaluation`, `metric_definitions`, `tie_break`, `implementations`, `score_on`, `optimize`, `direction` and `"board": {"label", "label_dtype", "where"}` in place of `label`, `horizon`, `weights`, `eval_filters` and `target`. Without a board `policy` is the dict of today, key for key. In `execution_plan`, add `where_columns(...)` to `required`, and write `scored_keys` also for a board that is scored on test.
  - `scoring_fingerprint` in `ranking/policy.py`: add the same `where_columns(plan["board"]["where"], batch.context)` to `required` when the plan has a board. Nothing else in `ranking/policy.py` changes: `freeze`, `_test`, `_recipe`, `Reference` and `comparability_key` read the translated spec and the two fingerprints. `results/_ranking.py`, `ranking/ledger.py` and `ranking/verification.py` do not change: `exclusion` takes the keys from `scored_keys`, compares them with `counts["rows"]` and with the index of the predictions table, and both are the whole partition in the board's order.
  - `bind_board`: with `request.board` and a plan that is not scored on test, set `plan["log_to_leaderboard"] = False` and the version of the board, and return before `freeze`. Today such a run of another config is reserved and ends as `incomplete`, because `run_task` gives it no headline, and the reference config stops in `freeze`. A file of the old shape keeps that behaviour.
  - S3: `_download` also fetches `project.board_uri(model)`, or `replay["plan"].get("board_uri")` for a replay, where it also puts the local copy in `replay["plan"]["board"]["uri"]`, as it does for the dataset. `dispatch` passes the address as `inputs["board_uri"]`, and `_execute` writes `plan["board_uri"]` next to `plan["dataset_uri"]`, before `bind_image`.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/project tests/ranking tests/evaluation tests/store tests/api -q`. Expected: all pass, the test of Task 1 too.
- [ ] **Step 5: Commit** with the message `Score every entry of a leaderboard on its own rows`.

### Task 7: A SageMaker job finds the rows of its leaderboard

**Files:**
- Modify: `src/machine_learning_lib/backends/cloud/worker.py` (new `board_file`, `execute`)
- Modify: `src/machine_learning_lib/backends/cloud/container.py` (`train`), `src/machine_learning_lib/backends/cloud/images.py` (`bind_image`)
- Test: `tests/cloud/test_board_rows.py` (new)

**Interfaces:** Produces `board_file(plan: dict, snapshot: Path, fetch: Callable[[str], Path]) -> Path | None` and `execute(..., board: Path | None = None)`.

- [ ] **Step 1: Write the failing test.**
```python
"""Where a SageMaker job reads the rows of its leaderboard."""

import pytest

from machine_learning_lib.backends.cloud.worker import board_file

def test_where_a_job_finds_the_rows_of_its_leaderboard(tmp_path):
    snapshot, fetched = tmp_path / "snapshot.parquet", []
    plan = {"dataset": {"uri": "/data/rows.parquet"}, "board": None}

    def fetch(uri):
        fetched.append(uri)
        return tmp_path / "board.parquet"

    assert board_file(plan, snapshot, fetch) is None
    assert board_file({**plan, "board": {"uri": "/data/rows.parquet"}}, snapshot, fetch) == snapshot and not fetched
    other = {**plan, "board": {"uri": "/cache/rows.parquet"}, "board_uri": "s3://example/board/rows.parquet"}
    assert board_file(other, snapshot, fetch) == tmp_path / "board.parquet"
    assert fetched == ["s3://example/board/rows.parquet"]
    with pytest.raises(ValueError, match="S3"):
        board_file({**plan, "board": {"uri": "/elsewhere/rows.parquet"}}, snapshot, fetch)
```
- [ ] **Step 2: Run it to see it fail.** Run: `.venv/bin/python -m pytest tests/cloud/test_board_rows.py -q`. Expected: FAIL with `cannot import name 'board_file'`.
- [ ] **Step 3: Implement.** The job reads the address, which is the smaller change. A second staged object would add a field to `Inputs`, and `request.json` is strict and written once (`backends/cloud/objects.py`, `backends/cloud/request.py`). Unless the field is left out whenever it is empty, an image built before this step would refuse every request, also of a file of the old shape.
  - `board_file`: no board gives `None`. A board that reads the file of the config gives the staged snapshot, because both names were resolved to the same path when the plan was made. A board with `board_uri` gives `fetch(board_uri)`. Else it raises `ValueError("A SageMaker job reads the dataset of the leaderboard from S3, or from the rows of the config")`.
  - `bind_image` calls it with a `fetch` that downloads nothing, so `ml validate` refuses before anything is staged. `train` in `container.py` calls it after `read_inputs`, with `cached_file(uri, client=clients.client("s3"), cache_dir=root)`, and passes the path to `execute`. `execute` puts it in `bound.board.uri`, next to the line that rebinds `dataset.uri`. Its existing check of the scoring evidence then proves that the job reads the rows that were validated.
  - An image built before this step ignores `plan["board"]`. That same check stops its job before any fit ("Scoring evidence differs from validated input"), or `restore_request` does when the board lists `bias` or `wape`, which that image does not know.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/cloud -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Let a SageMaker job read the rows of its leaderboard`.

### Task 8: The ranking of a leaderboard with blocks

**Files:**
- Modify: `src/machine_learning_lib/api/experiments.py` (`leaderboard`)
- Test: `tests/project/test_leaderboard_blocks.py`

**Interfaces:**
- Produces, for a file with blocks whose version is the one asked for: `body["metrics"]`, a list of `{"name", "role"}` in the order primary, tie-break, auxiliary. `body["rules"]` with `gates` in place of `checks`. On each ranked entry `failed_gates`, a list of `{"metric", "value", "min", "max"}`, in place of `failed_checks`. For a file of the old shape the answer is the one of today.

- [ ] **Step 1: Write the failing test.** It is the "done when" of the step, with four real runs, so it takes a few minutes. Add `import machine_learning_lib as ml` to the imports.
```python
def test_the_old_shape_keeps_its_key_and_the_blocks_rank_two_configs(shop):
    write(shop, "leaderboard.yaml", {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"})
    write(shop, "low", config("low", **OLD))
    before = ml.run("low", project=shop)
    assert before.metrics == {"test/rmse": pytest.approx((55 / 6) ** 0.5), "test/mae": pytest.approx(11 / 6)}
    assert before.headline.comparability_key == "65ec390d1acb2fc3f30989c2d7feef6e9f6d73a8c0c78e2bf07b04a2c5333632"

    write(shop, "leaderboard.yaml", {**BOARD, "version": 2})
    for name in ("low", "even"):
        write(shop, name, config(name))
    write(shop, "check", config("low", model_name="check", tasks={"train": {"score_on": "validation"}}))
    low, even, check = (ml.run(name, project=shop) for name in ("low", "even", "check"))
    assert low.metrics == RANKED
    assert even.metrics == {"test/rmse": pytest.approx(1.6**0.5), "test/bias": pytest.approx(0.0), "test/wape": pytest.approx(0.2)}
    # Three validation rows. low says 1, 3 and 0 for 2, 4 and 0.
    scores = {"rmse": (2 / 3) ** 0.5, "bias": -1 / 3, "wape": 1 / 3}
    assert check.metrics == {f"validation/{name}": pytest.approx(value) for name, value in scores.items()}
    assert low.table("predictions").index.tolist() == ["t1", "t2", "t3", "t4", "t5", "t6"]
    assert low.diagnostics["training_history"]["status"] == "unavailable" and check.headline is None

    found = ml.leaderboard(project=shop)
    rows = {row["template"]: row for row in found["entries"]}
    assert found["version"] == 2 and set(rows) == {"low", "even"}
    assert (rows["low"]["rank"], rows["even"]["rank"]) == (1, 2) and found["baseline_run_id"] == even.run_id
    assert low.headline.comparability_key == even.headline.comparability_key == found["comparability_key"]
    # low is first and fails the gate. It keeps its place and says why.
    assert rows["low"]["failed_gates"] == [{"metric": "bias", "value": pytest.approx(-0.2), "min": -0.1, "max": 0.1}]
    assert rows["even"]["failed_gates"] == [] and rows["even"]["tied_for_first"] is False
    roles = [("rmse", "primary"), ("bias", "auxiliary"), ("wape", "auxiliary")]
    assert found["metrics"] == [{"name": name, "role": role} for name, role in roles]
    waiting = {"metric": "bias", "segment": "empty_shelf", "min": -0.5, "max": 0.5, "status": "not scored yet"}
    assert found["rules"] == {"gates": [{"metric": "bias", "min": -0.1, "max": 0.1}, waiting], "tie_within": 0.01}
```
- [ ] **Step 2: Run it to see it fail.** Run: `.venv/bin/python -m pytest tests/project/test_leaderboard_blocks.py -q -k rank_two`. Expected: FAIL with `KeyError: 'failed_gates'`. Everything before that line passes.
- [ ] **Step 3: Implement** in `leaderboard`, after `judge`, which stays as it is. When `handle.blocks(name)` exists and has the version asked for: turn the names of `failed_checks` into `failed_gates`, each with the limits of its gate and the value `row["metrics"].get(f"test/{name}")` (a metric that the entry lacks fails with the value `None`, as a check does today). Give every ranked entry the list, also an empty one. Build `rules` from the gates of the file, where a gate with a segment gets `"status": "not scored yet"`, plus `tie_within` and `notes`. Add `metrics`. For another version, the saved rules are shown as today.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/project tests/api tests/cli -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Show the metrics and the failed gates of a leaderboard with blocks`.

### Task 9: The guides, and the whole suite

**Files:**
- Modify: `docs/experiments.md` (section "Competition rules"), `docs/models.md`, `docs/components.md` (the row of `metrics`), `README.md` (section "Compare experiments on a leaderboard"), `skills/ml-orient/SKILL.md`

- [ ] **Step 1:** In `docs/experiments.md`, after the paragraph on `compare: test_rows`, describe the file with blocks with a made-up example: `dataset`, `metrics` with `where` and the three roles, `gates`, and that `segments` are read now and scored in the next step. Say that such a file has no `compare`, `vary` or `checks`, that its entries are comparable whatever made them, that a run on the validation rows gets the same metrics and no place, and what `ml leaderboard` adds (`metrics`, `rules.gates`, `failed_gates`). In `docs/models.md`, say that a config of a folder with such a file leaves out `evaluation` and `trainer.strategy`, that the run always saves its predictions, and add `bias` and `wape` to the metrics. In `docs/components.md`, say that a metric may leave `direction` out and is then only shown. One sentence in `README.md` and in the skill: with blocks, read the metrics and the gates in the file, not in the config. Write in the plain style of the surrounding text, with no figure of a client.
- [ ] **Step 2: Run the whole suite.** Run: `.venv/bin/python -W error -m pytest -q tests`. Expected: all pass, with no new warning.
- [ ] **Step 3: Commit** with the message `Explain the leaderboard file with blocks`.

## Left for later

- Step 3: the scores by segment in `score_entry`, the two tables, `ml segments`, the gates on a segment, the W&B record, the views of the page, and the kind and the name of each entry in `ml leaderboard`.
- `ml evaluate` and the packages, which the package session builds on the seam above.
- `bias` for a binary model, read from `probability`. It needs one metric name with two inputs, which the registry does not have. Scoring weights for `bias` and `wape`.
- An answer written as an expression. In this step `dataset.label.definition` is one column.
- The class matrix from a saved predictions table. `score_entry` takes it only inside a `Predictions`, and step 3 needs it to score a saved multiclass table again.
- The positive class of a binary leaderboard. It is the one of each fitted model, so a config with an old label that declares another one is scored with its own.
- Folds and `tune` select on all the validation rows of a fold, not on the rows of `where`.
- A SageMaker run whose leaderboard reads a local file that is not the file of the config. It is refused. Staging a second object needs a new field in the strict `request.json`.
- The plan of a run holds the test keys twice, in the manifest and in `scored_keys`. Measure it with millions of rows, together with the time and the memory of `on_board`.

## Could not verify from the code

- The numbers of the "done when" of the spec. They are the numbers of three entries of the Claude doc, which are client data. The doc, read at its revision 60, agrees with the spec on this step. Task 8 proves the same behaviour with made-up rows, and someone with the client's rows must compare the real numbers by hand.
- "The key and the label" of the `dataset` block are taken to be written as in a config: `key: [...]` and `label: {definition, dtype}`. The spec and the doc only show `source`.
- A file with blocks is read in both places, the folder of the model and the shared `leaderboards` folder, with its `uri` relative to the folder of the model. The spec only shows the first place.
- That the role of a SageMaker training job may read the S3 address of the leaderboard's dataset. Access rules are outside the repository. Prepare jobs already read S3 addresses with the role of the same profile.
- That the four pinned values of Task 1 are the same on another platform. They rest on `pandas.util.hash_pandas_object`, which the library already trusts between a laptop and a SageMaker job.
- The whole path of a SageMaker job with a board, and that an image built before this step always stops. Both follow from reading `backends/cloud/worker.py` and `Project.restore_request`. Only `board_file` has a test, because the cloud tests are built on the example project, whose metric reads a context column and so cannot be on a leaderboard with blocks.
- How long the four runs of Task 8 take.

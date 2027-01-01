# Model package, step 3: `ml evaluate`

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ml evaluate NAME --project DIR` forecasts the dataset of the folder's leaderboard with a saved package, or with one saved model of another folder, and enters that leaderboard with the metrics that the leaderboard's own scoring gives.

**Architecture:** An entry has no config. Its request is built in code from two things: the leaderboard file of the folder, which gives the rows, the answer and the metrics, and the saved models, which give the input columns. After that it is a run of the `evaluate` task like any other. The loader of today reads the rows, `on_board` puts them on the rows of the leaderboard, `EvaluateTask` calls `predict` once and hands the table to `ctx.evaluate`, which calls `score_entry`. The result is saved and ranked by the code of today. The models travel to the worker by fingerprint, and each opens in its own process.

**Tech Stack:** Python 3.11, pydantic, DuckDB, pandas, pytest.

**Spec:** [One package for all the models of a forecast](https://claude.ai/artifact/PnzkvPM89PhzHbyofJcHgc), sections "Entries in the leaderboard" and "Where everything lives", and step 3 of "The order of the work". The scoring it calls is in `docs/superpowers/specs/2026-12-29-leaderboard-segments-design.md`, section "Entries, and the one scoring". Steps 1 and 2 are `docs/superpowers/plans/2026-12-29-model-package-step-1.md` and `2026-12-31-model-package-step-2.md`.

**Written against:** commit `faa374b` of the branch `claude/leaderboard-blocks-and-scoring`, which is not in `main` yet. Build nothing before that branch is merged. Then put this branch on `origin/main` and read these again, because this plan names them: `Project.scoring_board`, `Project.blocks`, `_board_outputs` and `Project.plan` in `config/project.py`, `Resolution` in `config/_identity.py`, `task_dataset`, `on_board` and `bind_board` in `backends/planning.py`, `dispatch` and `_download` in `backends/local.py`, `_execute` in `backends/worker.py`, `LocalTaskContext.evaluate` in `tasks/context.py`, `board_schema` and `score_entry` in `evaluation/entry.py`, `exclusion` in `ranking/verification.py` and `leaderboard` in `api/experiments.py`.

**Tried once before writing:** a throwaway script, on a merge of step 2 with `faa374b`, built the request of Task 1 by hand and ran the scored tests of Task 1 in one process. The package got the rmse and the bias worked out by hand, the two fingerprints of a config, and no reason to be left out of the ranking. Nothing of `config/_identity.py`, `backends/planning.py`, `tasks/` or `ranking/` had to change. The worker and `dispatch` of Task 2 were not tried.

**State on 2027-01-01:** the four tasks are built, on `main` with pull requests 39, 41, 43 and 44. The segments reached `main` as pull request 44, because pull request 42 had been merged into the branch of 41 after 41 was in `main`. Tasks 1, 2 and 4 were built first and Task 3 last. A fresh reviewer read the branch before Task 3, and its findings are fixed: a package file that names a model by a file or an S3 address is compared by SHA-256, one model alone gets the target of a config of the folder, and one regression model on another scale is refused. Two things differ from the text below: `saved_package` returns four values, with the SHA-256 of the saved package, and the two folders of the tests are a fixture in `tests/api/conftest.py`.

## Global Constraints

- `ml evaluate` computes no metric. Every number of an entry comes from `score_entry`, reached through `ctx.evaluate`. No test may pass with a second scoring.
- Only the leaderboard file of the folder names data. `ml evaluate` has no flag for a dataset, a package file has no key for one, and nothing is read from a config.
- The entry forecasts every row of the partition, also the rows that `metrics.where` leaves out. `score_entry` refuses a table with a missing or an extra row.
- A run scored on validation is never ranked. `--score-on validation` asks for no place, and `--leaderboard` together with it is refused by the message that `bind_board` gives today.
- An entry is saved and ranked by the code of today: `ResultStore.reserve`, `ResultStore.persist` and the ledger. Add no table, no column and no migration.
- Do not change what the leaderboard design owns: the leaderboard file and its keys, `config/_schema.py`, `config/_board.py`, `config/_identity.py`, `ranking/`, `evaluation/` and `tasks/`. If one of them must change for this step, stop and tell the session that owns it.
- The order across the two designs is agreed. Pull request 39 (step 1) merges first, then pull request 41 (the scoring), then step 2. Tasks 1 and 2 start when 39 and 41 are in `main`, and they may run while the leaderboard session builds its step 3. Tasks 3 and 4 wait until that step 3 is merged, because it changes what `leaderboard()` answers. That step 3 is pull request 42, on top of 41. Whoever merges second puts its branch on `main` again and runs the whole suite.
- Four files are shared with the leaderboard session: `backends/local.py`, `backends/worker.py`, `config/project.py` and `api/experiments.py`. Add functions of your own there. Do not move, rename or change the signature of anything that session wrote. That session keeps these as they are: `score_entry`, `board_rows`, `board_schema`, `Project.scoring_board`, `_board_outputs`, `task_dataset`, `on_board` and `bind_board`.
- A third session edits `api/experiments.py` too, on the branch `claude/leaderboard-segments-page`, for the page and the W&B record by segment. It changes the inside of `_read_segment_scores` and the last `return` of `sync`. Do not touch those two. Task 3 edits only the end of `leaderboard()`.
- Before a whole suite, check the free space of the disk with `df -h /System/Volumes/Data`. Under about 8 GB, do not start it. Run one suite at a time on this machine, and remove the run's own folder under the system's `pytest-of-<user>` folder when it ends.
- `ml evaluate` runs on this machine. A SageMaker profile is refused with a message. SageMaker is step 4.
- `ml evaluate` scores the saved package, never the file. Making a package stays the job of `ml package`.
- Never write in the folders of the retail project or in its results. Tests use the example project of this repo and small made-up rows.
- Keep private project names out of code, tests and docs. Say "the retail project". Keep its metric numbers out of the repo too.
- Use the shared words: metric, gate, entry, and the dataset of the leaderboard.
- Run tests with `.venv/bin/python -W error -m pytest`. Give every new test file a name that no other test file has. Set `ML_TEST_CACHE` to a private folder for the tests that start a worker.

## Review Focus

1. **A package file edited after it was saved.** Someone changes a cutoff, forgets `ml package` and runs `ml evaluate`. Expected: a refusal that names the file and says to run `ml package`. Without it the old numbers come back under the new file. Pinned in Task 2.
2. **A model needs a column that the dataset of the leaderboard lacks.** Expected: an error that names the model and the column, before any model is opened and before any row is read. Pinned in Task 1.
3. **A model gives no number for a row.** Expected: the run stops with the name of the model and the count of rows, and nothing is ranked. `dispatch` then saves it as failed, as it does for any run. Pinned in Task 1.
4. **The name of a single model has a slash,** `folder/run`. Expected: `ml leaderboard` and `ml inspect` show the entry like any other. Pinned in Task 3.
5. **The dataset of the leaderboard is an S3 file.** Expected: it is downloaded once before the worker starts, and the worker reads the local copy, as for a config. Pinned in Task 2, without AWS.

## The shape of an entry

One JSON object describes an entry. The parent process builds it, the plan of the run keeps it under `plan["entry"]`, and the result keeps it under `diagnostics["entry"]`.

```json
{"kind": "package", "name": "c", "version": 1, "sha256": "<of the saved package>",
 "models": [{"name": "chance", "sha256": "...", "project": "weekly", "run": "train-a1"},
            {"name": "units", "sha256": "...", "project": "weekly", "run": "train-b2"}],
 "join": {"formula": "chance * max(units, 1)", "parameters": {}}}

{"kind": "model", "name": "weekly/train-d7", "version": null, "sha256": "<of the model>",
 "models": [{"name": null, "sha256": "...", "project": "weekly", "run": "train-d7"}],
 "join": null}
```

- `name` is what the leaderboard shows: the package name, or the folder and the run of one model. The folder is the name of the directory of the project that owns the run. This is the name that the leaderboard spec gives to such an entry.
- `kind` is `package` or `model`, two of the three kinds of the leaderboard spec. The third, `saved forecast`, is a run of a config.
- The leaderboard session has this shape. Its views and `ml segments --entry` read the kind and the name from `plan["entry"]`. This step adds only `models` and `join` to each row of `leaderboard()["entries"]`.

---

### Task 1: The request of an entry

**Files:**
- Create: `src/machine_learning_lib/config/_entry.py`
- Modify: `src/machine_learning_lib/config/project.py` (one method)
- Test: `tests/project/test_entry_request.py`

**Interfaces:**
- Consumes: `Project.scoring_board(problem, *, name=None, files=None) -> BoardSpec | None`, `board_schema(uri) -> dict[str, str]`, `Resolution(request, sources, parent_digests, components, leaderboard, metric_definitions, task_logging)`, `metric_definitions(metrics, registry)`, `_board_outputs(options, task)`, `Entry(kind, name)` of `registry`.
- Produces:

```python
# config/_entry.py
def entry_resolution(
    project, entry: Mapping, schemas: Mapping[str, Mapping], *,
    score_on: str = "test", profile: str | None = None,
    request_id: str | None = None, files: Mapping | None = None,
) -> Resolution: ...

# config/project.py
def entry_plan(self, entry, schemas, **kwargs) -> Resolution:  # entry_resolution(self, ...)
```

`entry` has the shape above. `schemas` maps the SHA-256 of each model to its `schema.json` as a dict, with `inputs.names`, `inference_context` and `outputs`.

What the request holds:

| Field | Value |
| --- | --- |
| `task`, `model_name` | `"evaluate"`, `entry["name"]` |
| `problem` | `"regression"` for a package. For one model, `outputs.problem` of its schema |
| `board` | `project.scoring_board(problem, files=files)`. `None` is refused |
| `dataset` | `source="parquet"`, `uri`, `key`, `label_definition`, `label_dtype`, `test_period` and `validation_condition` from the board. `split_method` is `"source"` with a validation condition and `"none"` without. `features` are the input columns of all the models, each once, in the order first seen. `inference_context` is built the same way. `context=()`, `filters=()`. `label_kind` is the target kind of the problem |
| `pipeline` | `estimator=ComponentSpec("package", {"name", "version", "sha256"})` or `ComponentSpec("model", {"project", "run", "sha256"})`. For one model, `classes`, `positive_class`, `units` and `scale` come from its schema |
| `trainer` | `seed=0`, `optimize=board.primary`, its direction from the registry, `tie_break=board.tie_break`, `device` from the profile |
| `evaluation` | one `ComponentSpec` for each name of `board.metrics`, with the parameters that `Entry.validate({})` gives, as `Selection.component` does for a config |
| `options` | `_board_outputs(TaskOptions(score_on=score_on), "evaluate")` |
| `profile`, `backend`, `resources` | the named profile, or the first local profile of `mlproject.yaml` |

The `Resolution` has `components = {"task": the evaluate task, "pipeline.estimator.name": Entry("entry", kind), "evaluation.metrics.<i>.name": each metric in the order of the board}`, `leaderboard = Leaderboard(name=board.name, enabled=True)`, the metric definitions, and no sources. An `Entry` without a symbol has no defaults to add, so `Resolution._body` needs no change. The metrics are listed in the order of the board, because the fingerprint of the evaluation reads them in that order.

- [ ] **Step 1: Write the failing tests**

```python
"""The request of an entry is built from the leaderboard of its folder and its saved models."""

import json
import re

import pandas as pd
import pytest
import yaml

from machine_learning_lib.backends.execution import execute_task
from machine_learning_lib.backends.planning import bind_board, task_dataset
from machine_learning_lib.config import ConfigError, open_project
from machine_learning_lib.ranking import Reference, exclusion
from machine_learning_lib.runtime.package import Package
from machine_learning_lib.types import (
    ComponentSpec, FeatureSchema, Predictions, PredictionSchema, TaskOptions,
)

SETTINGS = "project_name: final\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
ROWS = pd.DataFrame(
    {
        "row_id": ["a1", "a2", "v1", "v2", "t1", "t2", "t3", "t4"],
        "part": ["train"] * 2 + ["validation"] * 2 + ["test"] * 4,
        "units": [1.0, 1.0, 2.0, 0.0, 4.0, 0.0, 6.0, 2.0],
        "flat": [1.0] * 8,
        "stock": [1, 1, 1, 1, 5, 5, 0, 5],
        "sold_before": [1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 5.0, 2.0],
        "price": [9.0, 9.0, 9.0, 9.0, 8.0, 9.0, 7.0, 9.0],
    }
)
SOURCE = {"uri": "rows.parquet", "test": "part == 'test'", "validation": "part == 'validation'"}
BOARD = {
    "name": "forecast", "version": 1, "reference": "flat",
    "dataset": {"source": SOURCE, "key": ["row_id"], "label": {"definition": "units", "dtype": "float"}},
    "metrics": {"where": "stock > 0", "primary": "rmse", "auxiliary": ["bias"]},
}
FLAT = {
    "model_name": "flat", "profile": "local", "problem": "regression",
    "dataset": {
        "source": {**SOURCE, "train": "part == 'train'"}, "key": ["row_id"], "features": ["flat"],
        "label": {"definition": "units", "dtype": "float"},
    },
    "pipeline": {"estimator": {"name": "finished_forecast"}}, "trainer": {"seed": 1},
}
A, B, P = "a" * 64, "b" * 64, "c" * 64
PACKAGE = {
    "kind": "package", "name": "c", "version": 1, "sha256": P,
    "models": [
        {"name": "chance", "sha256": A, "project": "weekly", "run": "train-a1"},
        {"name": "units", "sha256": B, "project": "weekly", "run": "train-b2"},
    ],
    "join": {"formula": "chance * max(units, 1)", "parameters": {}},
}
ONE = {
    "kind": "model", "name": "weekly/train-b2", "version": None, "sha256": B,
    "models": [{"name": None, "sha256": B, "project": "weekly", "run": "train-b2"}], "join": None,
}


def schema(problem, field, *names, context=()):
    outputs = {"problem": problem, "fields": [field], "classes": [], "positive_class": None}
    outputs |= {"units": None, "scale": "original"}
    return {"inputs": {"names": list(names)}, "inference_context": list(context), "outputs": outputs}


SCHEMAS = {
    A: schema("binary", "probability", "sold_before", "price"),
    B: schema("regression", "value", "price", "sold_before"),
}


class StandIn:
    """What a package needs from a model, with a made-up answer."""

    def __init__(self, answer, names, *, problem="regression", field="value"):
        self.answer, self.field = answer, field
        self.input_schema = FeatureSchema(
            names, dict.fromkeys(names, "numeric"), names, {name: name for name in names}
        )
        self.output_schema = PredictionSchema(problem, (field,))
        self.schema = {"inference_context": ()}

    def predict(self, X, *, context=None):
        return Predictions(pd.DataFrame({self.field: self.answer(X)}, index=X.index))


def models(units=lambda X: X["sold_before"]):
    half = StandIn(lambda X: 0.5, ("sold_before", "price"), problem="binary", field="probability")
    return {"chance": half, "units": StandIn(units, ("price", "sold_before"))}


@pytest.fixture
def final(tmp_path, monkeypatch):
    monkeypatch.delenv("ML_PROJECT", raising=False)
    root = tmp_path / "final"
    (root / "configs").mkdir(parents=True)
    (root / "mlproject.yaml").write_text(SETTINGS)
    (root / "leaderboard.yaml").write_text(yaml.safe_dump(BOARD))
    (root / "configs/flat.yaml").write_text(yaml.safe_dump(FLAT))
    ROWS.to_parquet(root / "rows.parquet", index=False)
    return root


def entered(root, entry=PACKAGE, predictor=None, *, score_on="test"):
    """Plan and run an entry in this process: its plan, its result and its scoring evidence."""
    project = open_project(root)
    resolution = project.entry_plan(entry, SCHEMAS, score_on=score_on, request_id="one")
    data = task_dataset(project, resolution.request)
    plan = resolution.execution_plan(data)
    bind_board(project, resolution, plan, None, None)
    predictor = predictor or Package(models=models(), join=PACKAGE["join"])
    result, evidence = execute_task(project, resolution.request, data, plan, predictor=predictor)
    return plan, result, evidence


def test_the_request_of_a_package_comes_from_the_leaderboard_and_the_models(final):
    project = open_project(final)
    request = project.entry_plan(PACKAGE, SCHEMAS, request_id="one").request
    assert (request.task, request.model_name, request.problem) == ("evaluate", "c", "regression")
    assert request.board == project.scoring_board("regression")
    data = request.dataset
    assert (data.source, str(data.uri)) == ("parquet", str(final / "rows.parquet"))
    assert (data.key, data.features) == (("row_id",), ("sold_before", "price"))
    assert (data.label_definition, data.label_dtype) == ("units", "float")
    assert (data.test_period, data.validation_condition) == (SOURCE["test"], SOURCE["validation"])
    assert (data.split_method, data.context, data.filters) == ("source", (), ())
    spec = ComponentSpec("package", {"name": "c", "version": 1, "sha256": P})
    assert request.pipeline.estimator == spec
    assert (request.trainer.optimize, request.trainer.direction) == ("rmse", "min")
    assert [metric.name for metric in request.evaluation] == ["rmse", "bias"]
    assert request.options == TaskOptions(score_on="test", outputs={"predictions": True})
    assert (request.profile, request.backend) == ("local", "local")


def test_the_request_of_one_model_has_its_own_problem_and_inputs(final):
    request = open_project(final).entry_plan(ONE, SCHEMAS, request_id="one").request
    assert (request.model_name, request.problem) == ("weekly/train-b2", "regression")
    assert request.dataset.features == ("price", "sold_before")
    spec = ComponentSpec("model", {"project": "weekly", "run": "train-b2", "sha256": B})
    assert request.pipeline.estimator == spec


def test_a_package_is_scored_by_the_leaderboard_and_can_be_ranked(final):
    plan, result, evidence = entered(final)
    # value is 0.5 * max(sold_before, 1): 1.5, 0.5, 2.5 and 1.0 against 4, 0, 6 and 2.
    # The third row has no stock, so three rows count, with errors -2.5, 0.5 and -1.0.
    # bias is the sum of the errors over the sum of the answer: -3.0 / 6.0.
    expected = {"test/rmse": pytest.approx(2.5**0.5), "test/bias": pytest.approx(-0.5)}
    assert result.metrics == expected
    assert result.diagnostics["counts"] == {"rows": 4, "counted_rows": 3}
    assert list(result.tables["predictions"]) == ["chance", "units", "value"]
    assert result.tables["predictions"].index.tolist() == ["t1", "t2", "t3", "t4"]
    reference = Reference.model_validate_json(json.dumps(plan["ranking_reference"]))
    assert evidence == (plan["fingerprints"]["scoring"],) == (reference.scoring,)
    assert exclusion(reference, plan, result, scoring_fingerprints=evidence) is None


def test_one_model_is_scored_on_its_own_number(final):
    plan, result, evidence = entered(final, ONE, models()["units"])
    # value is sold_before: 3, 1 and 2 against 4, 0 and 2 on the three rows that count.
    assert result.metrics["test/rmse"] == pytest.approx((2 / 3) ** 0.5)
    assert list(result.tables["predictions"]) == ["value"]
    reference = Reference.model_validate_json(json.dumps(plan["ranking_reference"]))
    assert exclusion(reference, plan, result, scoring_fingerprints=evidence) is None


def test_an_entry_has_the_two_fingerprints_of_a_config_of_the_folder(final):
    project = open_project(final)
    flat = project.plan("flat", request_id="flat")
    of_config = flat.execution_plan(task_dataset(project, flat.request))["fingerprints"]
    of_entry = entered(final)[0]["fingerprints"]
    assert of_entry["evaluation"] == of_config["evaluation"]
    assert of_entry["scoring"] == of_config["scoring"]


def test_the_validation_rows_give_validation_metrics_and_no_place(final):
    plan, result, _ = entered(final, score_on="validation")
    # 1.0 and 0.5 against 2 and 0.
    expected = {"validation/rmse": pytest.approx(0.625**0.5), "validation/bias": pytest.approx(-0.25)}
    assert result.metrics == expected
    assert plan["log_to_leaderboard"] is False and "ranking_reference" not in plan


def test_a_missing_column_names_the_model_and_the_column(final):
    wide = {**SCHEMAS, B: schema("regression", "value", "price", "shelf")}
    message = "The model 'units' of the package c needs the column 'shelf'"
    with pytest.raises(ConfigError, match=re.escape(message)):
        open_project(final).entry_plan(PACKAGE, wide, request_id="one")


def test_a_model_that_reads_the_answer_is_refused(final):
    leak = {**SCHEMAS, B: schema("regression", "value", "price", "units")}
    with pytest.raises(ConfigError, match="reads the answer of the leaderboard forecast: 'units'"):
        open_project(final).entry_plan(PACKAGE, leak, request_id="one")


def test_a_row_without_a_number_stops_the_run(final):
    def some(X):
        return X["sold_before"].where(X["sold_before"] < 5)

    package = Package(models=models(some), join=PACKAGE["join"])
    with pytest.raises(ValueError, match="The model 'units' gave no number for 1 rows"):
        entered(final, PACKAGE, package)


def test_a_folder_without_a_leaderboard_of_blocks_is_refused(final):
    old = {"name": "forecast", "version": 1, "reference": "flat", "compare": "test_rows"}
    (final / "leaderboard.yaml").write_text(yaml.safe_dump(old))
    with pytest.raises(ConfigError, match="leaderboard.yaml.*metrics block"):
        open_project(final).entry_plan(PACKAGE, SCHEMAS, request_id="one")
    (final / "leaderboard.yaml").unlink()
    with pytest.raises(ConfigError, match="leaderboard.yaml"):
        open_project(final).entry_plan(PACKAGE, SCHEMAS, request_id="one")


def test_validation_needs_validation_rows(final):
    board = yaml.safe_load((final / "leaderboard.yaml").read_text())
    del board["dataset"]["source"]["validation"]
    (final / "leaderboard.yaml").write_text(yaml.safe_dump(board))
    with pytest.raises(ConfigError, match="forecast has no validation rows"):
        open_project(final).entry_plan(PACKAGE, SCHEMAS, score_on="validation", request_id="one")


def test_the_profile_is_a_local_one(final):
    remote = {
        "backend": "sagemaker", "region": "us-east-1", "image": "cpu",
        "role_arn": "arn:aws:iam::123456789012:role/Example", "s3_prefix": "s3://example/runs",
        "instance_type": "ml.m5.large", "instance_count": 1, "timeout_seconds": 300,
        "max_concurrent_jobs": 1,
    }
    image = {"base": "ml-cpu@sha256:" + "2" * 64, "repository": "example-cpu"}
    marker = {"project_name": "final", "templates": "configs", "images": {"cpu": image}}
    marker["profiles"] = {"remote": remote, "mac": {"backend": "local"}}
    (final / "mlproject.yaml").write_text(yaml.safe_dump(marker, sort_keys=False))
    project = open_project(final)
    assert project.entry_plan(PACKAGE, SCHEMAS, request_id="one").request.profile == "mac"
    with pytest.raises(ConfigError, match="runs on this machine"):
        project.entry_plan(PACKAGE, SCHEMAS, profile="remote", request_id="one")
    with pytest.raises(ConfigError, match=re.escape("['mac', 'remote']")):
        project.entry_plan(PACKAGE, SCHEMAS, profile="none", request_id="one")
```

- [ ] **Step 2: Run them and see them fail.** `.venv/bin/python -W error -m pytest -q tests/project/test_entry_request.py`. Expected: every test fails, because `Project` has no `entry_plan`.
- [ ] **Step 3: Implement `entry_resolution` and `Project.entry_plan`.** Check in this order, each with a `ConfigError`: the kind of the entry, a schema for every model, the profile, the leaderboard of blocks, the validation condition when `score_on` is validation, the answer column among the inputs, and every input column against `board_schema(board.uri)`. No model is opened and no row is read here.
- [ ] **Step 4: Run them and see them pass.** Then run `tests/project` and `tests/ranking` whole. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Build the request of an entry from its leaderboard and its models`.

---

### Task 2: An entry enters the leaderboard

**Files:**
- Create: `src/machine_learning_lib/backends/entries.py`, `src/machine_learning_lib/api/entries.py`
- Modify: `src/machine_learning_lib/backends/local.py`, `src/machine_learning_lib/backends/worker.py`, `src/machine_learning_lib/api/packages.py`, `src/machine_learning_lib/api/__init__.py`, `src/machine_learning_lib/__init__.py`, `src/machine_learning_lib/config/project.py`
- Test: `tests/api/test_entry_runs.py`

**Interfaces:**
- Consumes: `Project.entry_plan` of Task 1, `ResultStore.read_package` and `has_package`, `is_package_name`, `model_location`, `resolve_archive`, `read_join`, `read_package_file`, `load_verified`, `verify_archive`, `Package(models=..., join=..., close_models=True)`.
- Produces:

```python
# backends/entries.py
@dataclass(frozen=True)
class SavedEntry:
    description: dict                         # "The shape of an entry"
    archives: Mapping[str, VerifiedArchive]   # by SHA-256

def stage(work: Path, entry: SavedEntry) -> None: ...          # the parent writes models/<sha256>.tar.gz
def staged(work: Path, description: Mapping) -> dict[str, VerifiedArchive]: ...  # the worker checks each SHA-256
def model_schemas(archives: Mapping[str, VerifiedArchive]) -> dict[str, dict]: ...  # schema.json of each
def open_entry(description: Mapping, archives: Mapping[str, VerifiedArchive], *, cache_dir: Path): ...

# api/packages.py
def saved_package(name: str, project) -> tuple[int, dict, dict[str, VerifiedArchive]]: ...

# api/entries.py
def saved_entry(name: str, project, *, read_object=None) -> SavedEntry: ...
def evaluate(
    entry: str, *, project=None, score_on="test", profile=None, request_id=None,
    retry_failed=False, tracker=None, cache_dir=None, log_to_leaderboard=None, agent=None,
    actor=None, experiment_id=None, experiment_label=None, baseline_run_id=None, max_runs=None,
    max_seconds=None, max_test_runs=None, hypothesis=None, parent_run_id=None, read_object=None,
) -> RunResult: ...

# backends/local.py
def dispatch(project, action, model=None, *, ..., entry: SavedEntry | None = None, score_on="test"): ...
```

- `saved_package` returns the version, the parsed document and the verified archives by model name. `open_package` is rewritten on it and keeps its behaviour and its messages.
- `open_entry` returns what `EvaluateTask` needs: for a package, a `Package` of isolated models that closes them, and for one model, `load_verified(archive, isolated=True, cache_dir=cache_dir)`. Both are context managers.
- `ml.evaluate` and `Project.evaluate(entry, **kwargs)` are the public names. `machine_learning_lib.evaluation.evaluate` is another function and keeps its place.

How `saved_entry` reads a name:

| The name | The entry |
| --- | --- |
| A plain name with a saved package in the results of the folder | That package, at its newest version |
| A plain name with a file in `packages/` and no saved package | Refused: `<file> is not saved yet. Run ml package NAME first` |
| A name with a slash that `model_location` reads as a run, such as `../weekly/train-d7` or `./train-x` | That model. Its name is the directory name of the owning project, a slash and the run |
| Anything else: a file, an `s3://` address, an unknown plain name | Refused: `Expected the name of a saved package of this folder, or FOLDER/RUN for one saved model` |

Before a saved package is returned, compare it with `packages/NAME.yaml` if that file exists: the names of the models in order, the run that each reference names (`model_location` reads no archive), and the join after `read_join`. Any difference is a `ConfigError`: `<file> changed since version N of the package was saved. Run ml package NAME, then evaluate it`. A missing file is fine, because the saved package stands on its own.

What `dispatch` does for an entry, next to what it does for a config:

- `task` is `"evaluate"` and `model` is `None`. The check that only `evaluate` takes a source also accepts an entry in place of a source.
- The S3 files to download are the dataset of the folder's leaderboard and the source of its reference config. There is no config of the entry to read them from.
- No extras are installed for an estimator, because every model opens in its own environment.
- `stage(work, entry)` writes the archives, and `inputs` gets `"entry": entry.description` and `"score_on"`.
- Everything after the plan is unchanged: `bind`, `preview`, `reserve`, `execute`, `persist`, `fail` and the tracker.

What the worker does for an entry:

- It reads the archives with `staged`, which verifies each one before anything else touches it.
- It plans with `project.entry_plan(entry, model_schemas(archives), score_on=..., profile=..., request_id=..., files=...)` in place of `project.plan`. `_validate_source` is for a config and is skipped.
- It sets `plan["entry"]` to the description before the run fingerprint is taken.
- At `execute`, the predictor is `open_entry(...)`, entered on the same `ExitStack` as a source model is today.
- It adds the description to `result.diagnostics["entry"]`, as `source_sha256` is added today.

- [ ] **Step 1: Write the failing tests** in `tests/api/test_entry_runs.py`. They start workers, so they share one cache through `ML_TEST_CACHE`, as `tests/api/test_saved_packages_api.py` does.

The fixture is two folders in one temporary directory, as in the real case. `example` is the example project of the repo, where `example.baseline` is trained as `chance` and `example.regression` as `units`. `final` is a second project next to it, with `mlproject.yaml` (`project_name: final`, `templates: configs`, one local profile), `rows.parquet`, `leaderboard.yaml`, `configs/flat.yaml` and `packages/c.yaml`. `rows.parquet` is `example/data/rows.parquet` with three more columns: `answer`, a made-up float, `part`, which marks about a third of the rows as validation and the rest as test, plus two rows of train, and `flat`, which is 1.0. The leaderboard has the key of the example rows, the label `answer`, `primary: rmse` and `auxiliary: [bias]`. `flat.yaml` is a `finished_forecast` on `flat`, and it is the reference. `c.yaml` names `../example/<run of chance>` and `../example/<run of units>` with the join `chance * max(units, 1)`.

- `test_a_package_enters_the_leaderboard`: after `final.package("c")`, `run = ml.evaluate("c", project=final)`. Then `run.status == "completed"`, `run.task == "evaluate"` and `run.template == "c"`. `run.metrics["test/rmse"]` equals, with `pytest.approx`, the root of the mean squared error that the test computes itself from `ml.Package(...).predict` on the test rows and `answer`. `run.table("predictions")` has the columns `chance`, `units` and `value` and one row for each test row. `run.diagnostics["entry"]` has `kind == "package"`, `version == 1`, the two models with their runs, and the join. `run.diagnostics["ranking"]["eligible"] is True`. `ml.get_run(run.run_id, project=final)` gives the same metrics.
- `test_one_model_of_another_folder_enters_directly`: `ml.evaluate(f"../example/{units.run_id}", project=final)`. The template is `f"example/{units.run_id}"`, the predictions have the column `value`, the metric equals the one the test computes from that model's own `value`, and `diagnostics["entry"]["kind"] == "model"`.
- `test_the_validation_rows_are_scored_and_not_ranked`: `ml.evaluate("c", project=final, score_on="validation")` has `validation/rmse`, no `test/` metric and no `ranking` in its diagnostics. With `log_to_leaderboard=True` it raises with a message that matches `"never ranked"`, and no run is left in `ml.list_runs(project=final)` for that request.
- `test_an_edited_file_is_refused_until_it_is_saved_again`: after `final.package("c")`, write the file again with the join `chance * max(units, 2)`. `ml.evaluate("c", project=final)` raises `ConfigError` that matches `"changed since version 1"` and names the file. After `final.package("c")` again it runs, and its `diagnostics["entry"]["version"] == 2`. With the file deleted, it still runs.
- `test_a_file_that_is_not_saved_and_an_unknown_name_are_refused`: with a new file `d.yaml` and no `ml package`, the error matches `"is not saved yet. Run ml package d first"`. `ml.evaluate("nothing", project=final)` matches `"Expected the name of a saved package"`. `ml.evaluate("exports/model.tar.gz", project=final)` matches the same message.
- `test_an_s3_dataset_is_downloaded_before_the_worker_starts`: copy `rows.parquet` to another place, set `dataset.source.uri` of the leaderboard to `s3://example/rows.parquet`, and replace `cached_file` in `backends.local` with a function that returns the copy for that address and counts its calls. The entry runs, its `test/rmse` is the one of the first test, and the function was called with that address. Follow the way `tests/cloud/test_board_rows.py` of the leaderboard design stands in for S3.

- [ ] **Step 2: Run them and see them fail.** `ML_TEST_CACHE=<a private folder> .venv/bin/python -W error -m pytest -q tests/api/test_entry_runs.py`. Expected: every test fails, because `machine_learning_lib` has no `evaluate`.
- [ ] **Step 3: Implement,** in this order: `saved_package` with `open_package` on it, `backends/entries.py`, `saved_entry`, the worker, `dispatch`, `evaluate`, the exports and `Project.evaluate`.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Run every test,** because Tasks 3 and 4 may wait a while. `ML_TEST_CACHE=<a private folder> .venv/bin/python -W error -m pytest -q tests`, in the background. Expected: all pass.
- [ ] **Step 6: Commit** with the message `Enter a leaderboard with a saved package or one saved model`. If the leaderboard session's step 3 is not merged yet, stop here and report. Tasks 1 and 2 stand on their own: `ml.evaluate` works from Python, and the command comes with Task 4.

---

### Task 3: The leaderboard shows the models and the join

**Files:**
- Modify: `src/machine_learning_lib/api/experiments.py`
- Test: `tests/api/test_entry_runs.py`

**Interfaces:**
- Consumes: `plan["entry"]` of Task 2.
- Produces: every row of `leaderboard(...)["entries"]` has `models` and `join`. For a run with `plan["entry"]`, `models` is its list of models, each with `name`, `project`, `run` and `sha256`, and `join` is its join, or `None` for one model. For every other run, `models` is `[]` and `join` is `None`.

Read the entries of all the rows with one query on `runs`, next to the query that reads their experiments today. Add nothing to `ranking/` and nothing to the page. The leaderboard session's step 3 adds `name`, `kind` and `segments` to each row of a leaderboard with blocks, and it reads the kind from `plan["entry"]["kind"]`. Put `models` and `join` beside them and change none of the three. Of the four shared files, that step 3 edits only `api/experiments.py`, so this task is the only one that meets it.

Checked against commit `2bb070d`, the head of pull request 42. The edit of this task goes in the last part of `leaderboard()`: the query on `runs` that reads the experiments, and the loop after it that fills every row. `_read_entries` gives a ranked row its `name` from the config name of the run and its `kind` from `plan["entry"]["kind"]`, and without that key it says `saved forecast` for a `finished_forecast` and `model` for the rest. So an entry of this step shows the name and the kind that Task 2 saved, with no code here. `_read_segment_scores` and `sync` are not part of this task.

- [ ] **Step 1: Write the failing test** `test_the_leaderboard_shows_the_models_and_the_join_of_each_entry`. Enter the reference with `final.run("flat")`, the package and the single model. `ml.leaderboard(project=final)["entries"]` has three rows with a rank. The row of `c` has two models named `chance` and `units` with their runs, and `join == {"formula": "chance * max(units, 1)", "parameters": {}}`. The row of `example/<run>` has one model and `join is None`. The row of `flat` has `models == []` and `join is None`. The three rows have, as `(name, kind)`: `("c", "package")`, `(f"example/{units.run_id}", "model")` and `("flat", "saved forecast")`. `ml.inspect_run(run_id, project=final)` works for the row with the slash, and its `plan["entry"]["name"]` is that name.
- [ ] **Step 2: Run it and see it fail** on the missing key `models`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run `tests/api/test_entry_runs.py`, `tests/api/test_experiments.py` and `tests/dashboard`.** Expected: all pass.
- [ ] **Step 5: Commit** with the message `Show the models and the join of an entry in the leaderboard`.

---

### Task 4: The command and the guide

**Files:**
- Modify: `src/machine_learning_lib/cli/commands.py`, `docs/python.md`, `README.md`
- Test: `tests/api/test_evaluate_command.py`

**Interfaces:**
- `ml evaluate ENTRY --project DIR [--score-on test|validation] [--profile NAME] [--retry-failed] [--json]`, with the same options as `ml run` for the request ID, the agent, the actor, the experiment, the budgets, the hypothesis, the parent run and `--leaderboard / --no-leaderboard`. It prints `api.describe(run)`. An error exits with code 2, as the other commands do.
- It has no option for a dataset, a config, a source or a segments file.

- [ ] **Step 1: Write the failing tests** with the `cli` helper of `tests/api/test_package_command.py` and the two folders of Task 2 (move the fixture to `tests/api/conftest.py` if both files need it).
  - `test_the_command_enters_a_package`: `cli(final, "evaluate", "c")` returns `task == "evaluate"`, `template == "c"`, `metrics["test/rmse"]` and `diagnostics["entry"]["models"]`.
  - `test_the_command_scores_on_validation`: with `--score-on validation` the metrics are `validation/...`.
  - `test_the_command_has_no_option_for_data`: `--inputs x`, `--source x` and `--segments-file x` each exit with code 2.
  - `test_an_error_names_what_to_do`: `cli(final, "evaluate", "d")` for a file that is not saved exits with code 2 and prints the message of Task 2.
- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Add the command.** Move the options that `validate`, `run` and `submit` share with it into one helper, so the two lists cannot drift.
- [ ] **Step 4: Write the guide.** In `docs/python.md`, after "Save a package with its models", add "Enter a leaderboard with a package or one model": the three ways into a leaderboard, the command, `ml.evaluate`, what the entry shows, that the dataset is the one of the folder's leaderboard, that an edited file needs `ml package` first, `--score-on validation` for choosing a cutoff, and that every model must open on this machine. In `README.md`, add `ml package` and `ml evaluate` to the list of commands. If the branch that renames things in `docs/design.md` is merged by then, bring that guide in line with packages here. If not, leave it and say so in the pull request.
- [ ] **Step 5: Run every test.** `ML_TEST_CACHE=<a private folder> .venv/bin/python -W error -m pytest -q tests`, in the background. Expected: all pass.
- [ ] **Step 6: Commit** with the message `Add ml evaluate and describe the entries of a leaderboard in the guide`.

---

## Check on real models, after Task 4

This is run by hand and leaves nothing in the repo. It writes nothing in the retail project's folders or results. It needs two things from the session that plans the retail project: the leaderboard file of the forecast in the new shape, and its dataset with the input columns of the models. Neither exists yet, and that session gives their paths when they do. Until then the check waits, and the pull request says so.

1. Make a scratch folder outside every repo with a copy of that leaderboard file, its reference config and what that config needs, and its own empty results. Point `ML_CACHE_DIR` at a scratch cache that holds copies of the Python packages that the models were trained with.
2. Write the package file of the two-model design, naming the two runs by the folder of the project that trained them. Run `ml package`, then `/usr/bin/time -l ml evaluate` on it.
3. Enter the one-model design directly, by its folder and run.
4. Enter the three-model design from its package.
5. For each entry, compare `test/rmse` with the number that the design doc gives for it. Report the seconds and the peak memory of each run next to `budget.seconds_per_run` of the leaderboard, and the size of the plan that each run saved.
6. Check that the results file of the retail project has the size and the date it had before.

If a number differs, report both numbers and the count of rows, and do not tune anything to close the gap.

## Choices made in this plan

Each one can change before the build.

| Choice | Why | What it costs |
| --- | --- | --- |
| The request of an entry is built in code, not from a made-up config | A config describes a model to train. An entry trains nothing, and the checks of a config ask for an estimator that the registry knows | A second place builds a request. The test of the two fingerprints keeps it in step with a config |
| The rows are read by the loader of today and put in order by `on_board` | The scoring fingerprint is then the one of a config by construction | The file is read twice and the input table is copied once. The real check measures it |
| `ml evaluate` refuses a package file that changed since it was saved | The old numbers under the new file would mislead | One more message. Someone who wants the saved version must put the file back or delete it |
| The single model is named by its folder and run | It is the name that the leaderboard spec gives | A name with a slash, which two tests cover |
| A new entry each time, unless a request ID is given | It is how `ml run` works | Each try counts against the budget of the leaderboard |
| No preview command for an entry | Nobody asked for one | A budget that would refuse the run is only seen when it starts |
| The first local profile, unless one is named | An entry has no config to name a profile | Two local profiles need `--profile` to pick the second |

## Left for later

- SageMaker for an entry, which is step 4.
- Older versions of a package, which step 5 opens.
- The segments and the gates on a segment of an entry. They come with the leaderboard session's step 3, through `score_entry`, with no change here.
- The kind and the name of every entry in `ml leaderboard` and on the page, which are the leaderboard session's.
- The deferred minors of steps 1 and 2.

## Could not verify from the code

- Nothing here checks the problem of the reference. The comparison of today also hashes `problem`, and a package is always a regression, so a package only matches a leaderboard whose reference is one. The session that plans the retail project says its forecast reference is a regression. The leaderboard spec does not list `problem` in the comparison key, and the leaderboard session knows.
- The memory of one run on the real dataset. The loader holds the input columns once, `on_board` copies them once, and the plan keeps the keys of the scored rows twice. The leaderboard session lists the same doubt.
- That nothing else reads the config name of a run as a file name. `Project.reference` and `ml validate` take a config name from the caller, not from a saved run, but the page and the W&B record were not read for this.
- That `finished_forecast` stays a built-in estimator. The tests use it for the reference.
- Checked since: an entry gets its scores by segment like any run. The test of Task 3 gives the leaderboard file one segment, and `ml segments` gives the package the rmse that the test works out itself on those rows.

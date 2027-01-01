# The Leaderboard File In Its Folder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A model folder can hold its own `leaderboard.yaml`, every config of that folder is on it without a line of its own, and `ml leaderboard` and `ml dashboard` need only `--project`.

**Architecture:** `Project` learns where the board of its folder is, and `Project.plan` turns that into the membership that the rest of the library already reads (`Resolution.leaderboard`). `board_spec` reads the folder file first and the shared folder second. Nothing about the shape of the file, the ranking or the scores changes in this step.

**Tech Stack:** Python 3.11, pydantic, DuckDB result store, pytest. Run tests with `.venv/bin/python -m pytest`.

**Spec:** `docs/superpowers/specs/2026-12-29-leaderboard-segments-design.md`, section "Steps", step 1. Steps 2 and 3 get their own plans.

## Global Constraints

- The file is `<model folder>/leaderboard.yaml`. A project without that file keeps the lookup of today: `<leaderboards folder>/<name>.yaml`, named by the config's `leaderboard.name`.
- The file keeps its `name`. A file moved from the shared folder to the model folder is the same leaderboard: same key, same version, same entries.
- `leaderboard: {enabled: false}` in a config still keeps a trial out of the ranking.
- Files written the old way keep loading and give the same numbers and the same keys.
- Nothing under `src/machine_learning_lib/pipeline/` or `src/machine_learning_lib/artifacts/` changes.
- Every existing test stays green. Run the whole suite with `.venv/bin/python -W error -m pytest -q tests` before the step is called done.

## Review Focus

1. **A folder file and a shared file with the same name.** The folder file wins, without an error. Test in Task 1.
2. **A config that still names the board** (`leaderboard: {name: units}`) after the file moved. It keeps working when the name is the folder's, and is refused with both names when it is another. Tests in Task 1.
3. **A replay of an older run.** The worker of a replay opens a folder that has only `mlproject.yaml`. A config with `leaderboard: {enabled: false}` and no name must resolve to no membership there, not to an error. Test in Task 1.
4. **A folder with its own `mlproject.yaml`,** not a shared one. Its `leaderboard.yaml` works the same. Test in Task 1.
5. **`ml leaderboard` with no name in a folder without the file.** It stops and says to name a leaderboard or add the file. Test in Task 2.

---

### Task 1: The folder's board and who is on it

**Files:**
- Modify: `src/machine_learning_lib/config/_schema.py` (class `Leaderboard`)
- Modify: `src/machine_learning_lib/config/project.py` (`Project.board_file`, `Project.board_path`, `Project.board_name`, `Project._membership`, `Project.plan`, `Project.reference`)
- Modify: `src/machine_learning_lib/backends/planning.py` (`board_spec`, `bind_board`)
- Test: `tests/project/test_folder_leaderboard.py` (new)

**Interfaces:**
- Produces: `Project.board_file -> Path` (`root / "leaderboard.yaml"`, whether it exists or not).
- Produces: `Project.board_name() -> str | None`: the `name` of the folder file, or `None` without the file. A file without a text `name` raises `ConfigError` naming the path.
- Produces: `Project.board_path(name: str | None) -> Path`: the folder file when it exists, else `leaderboards / f"{name}.yaml"`.
- Produces: `board_spec(project, name: str | None = None) -> LeaderboardSpec`. With the folder file it reads that file, and raises `ValueError("The leaderboard of this folder is A, not B")` when `name` is given and differs. Without it, it needs `name` and behaves as today.
- `Leaderboard.name` becomes `Text | None = None`.

- [ ] **Step 1: Write the failing tests** in `tests/project/test_folder_leaderboard.py`.

Build the fixture as `tests/project/test_shared_settings.py` does (`SETTINGS`, `CONFIG`, a `shop` with the folders `first` and `second`), with these differences: `CONFIG` has no `leaderboard` key, each folder has its own `rows.parquet` and `configs/mae.yaml`, and each folder has `leaderboard.yaml` with `{"name": "first-units", "version": 1, "reference": "mae", "vary": ["trainer.seed"]}` (`second-units` in the second). There is no `leaderboards` folder.

```python
def test_every_config_of_the_folder_is_on_its_leaderboard(shop):
    run = ml.run("mae", project=shop / "first")
    board = ml.leaderboard("first-units", project=shop / "first")
    assert [row["run_id"] for row in board["entries"]] == [run.run_id]
    assert board["entries"][0]["rank"] == 1
    assert open_project(shop / "first").reference("mae") == "mae"


def test_each_folder_ranks_in_its_own_leaderboard(shop):
    first = ml.run("mae", project=shop / "first")
    second = ml.run("mae", project=shop / "second")
    assert [r["run_id"] for r in ml.leaderboard("first-units", project=shop / "first")["entries"]] == [first.run_id]
    assert [r["run_id"] for r in ml.leaderboard("second-units", project=shop / "second")["entries"]] == [second.run_id]


def test_a_config_that_extends_another_is_on_it_too(shop):
    child = {"extends": "mae.yaml", "model_name": "seed-2", "trainer": {"seed": 2}}
    (shop / "first/configs/seed-2.yaml").write_text(yaml.safe_dump(child))
    ml.run("mae", project=shop / "first")
    run = ml.run("seed-2", project=shop / "first")
    ranked = {r["run_id"]: r["rank"] for r in ml.leaderboard("first-units", project=shop / "first")["entries"]}
    assert ranked[run.run_id] is not None


def test_a_trial_can_stay_out_of_the_ranking(shop):
    write(shop / "first/configs/mae.yaml", leaderboard={"enabled": False})
    run = ml.run("mae", project=shop / "first")
    assert run.status == "completed"
    plan = ml.project(shop / "first").get_run(run.run_id).plan
    assert plan["log_to_leaderboard"] is False and plan["leaderboard"]["name"] == "first-units"


def test_a_config_may_still_name_the_board_of_its_folder(shop):
    write(shop / "first/configs/mae.yaml", leaderboard={"name": "first-units"})
    assert ml.run("mae", project=shop / "first").status == "completed"


def test_a_config_cannot_name_another_leaderboard(shop):
    write(shop / "first/configs/mae.yaml", leaderboard={"name": "other"})
    with pytest.raises(ConfigError, match="first-units.*other|other.*first-units"):
        open_project(shop / "first").plan("mae")


def test_the_folder_file_wins_over_a_shared_one_with_its_name(shop):
    (shop / "leaderboards").mkdir()
    shared = {"name": "first-units", "version": 9, "reference": "mae"}
    (shop / "leaderboards/first-units.yaml").write_text(yaml.safe_dump(shared))
    assert board_spec(open_project(shop / "first")).version == 1


def test_moving_the_file_to_the_folder_keeps_the_ranking(shop):
    (shop / "leaderboards").mkdir()
    (shop / "first/leaderboard.yaml").rename(shop / "leaderboards/first-units.yaml")
    write(shop / "first/configs/mae.yaml", leaderboard={"name": "first-units"})
    before = ml.run("mae", project=shop / "first")
    (shop / "leaderboards/first-units.yaml").rename(shop / "first/leaderboard.yaml")
    write(shop / "first/configs/mae.yaml", leaderboard=None)
    board = ml.leaderboard("first-units", project=shop / "first")
    assert [r["run_id"] for r in board["entries"]] == [before.run_id] and board["entries"][0]["rank"] == 1


def test_a_folder_with_its_own_settings_can_have_the_file(shop):
    (shop / "first/mlproject.yaml").write_text(
        "project_name: alone\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
    )
    run = ml.run("mae", project=shop / "first")
    assert [r["run_id"] for r in ml.leaderboard("first-units", project=shop / "first")["entries"]] == [run.run_id]


def test_without_the_file_a_nameless_line_means_no_leaderboard(shop):
    (shop / "first/leaderboard.yaml").unlink()
    write(shop / "first/configs/mae.yaml", leaderboard={"enabled": False})
    assert open_project(shop / "first").plan("mae").leaderboard is None


def test_a_file_without_a_name_is_named_in_the_error(shop):
    (shop / "first/leaderboard.yaml").write_text("version: 1\nreference: mae\n")
    with pytest.raises(ConfigError, match="leaderboard.yaml"):
        open_project(shop / "first").plan("mae")
```

`write(path, **changes)` is a helper of the test file: it loads the YAML, sets each key (or removes it when the value is `None`) and writes it back.

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/project/test_folder_leaderboard.py -q`
Expected: every test fails, the first ones with `Opting in requires a leaderboard name` or a missing file under `leaderboards/`.

- [ ] **Step 3: Implement.**

- `Leaderboard.name: Text | None = None` in `config/_schema.py`.
- In `config/project.py`: the three producers above, and `_membership(self, doc, declared: Leaderboard | None) -> Leaderboard | None`:
  - with the folder file: the name is the file's. A declared name that differs raises `doc.error("leaderboard.name", declared.name, f"The leaderboard of this folder is {name}")`. Return `Leaderboard(name=name, enabled=declared.enabled if declared else True)`.
  - without it: return `declared` when it has a name, else `None`.
- `Project.plan` passes `self._membership(doc, template.leaderboard)` to `Resolution` in place of `template.leaderboard`.
- `Project.reference` reads `self.board_path(name)`, where `name` is the folder's or the config's.
- `board_spec` and `bind_board` in `backends/planning.py` use `project.board_path(...)`. The check "Leaderboard name differs from its filename" only applies to a file of the shared folder.

- [ ] **Step 4: Run the new tests and the ones around them**

Run: `.venv/bin/python -m pytest tests/project tests/ranking tests/api -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/project/test_folder_leaderboard.py src/machine_learning_lib/config src/machine_learning_lib/backends/planning.py
git commit -m "Read the leaderboard of a model folder from its own file"
```

### Task 2: Commands that need only the project

**Files:**
- Modify: `src/machine_learning_lib/api/experiments.py` (`leaderboard`, `findings`)
- Modify: `src/machine_learning_lib/cli/experiments.py` (the `leaderboard` arguments)
- Test: `tests/project/test_folder_leaderboard.py`

**Interfaces:**
- Consumes: `Project.board_name()`, `Project.board_path(name)`, `board_spec(project, name=None)` from Task 1.
- Produces: `api.leaderboard(name=None, *, project=None, ...)`. Without a name it uses the folder's. `api.findings(run_id=None, *, project=None, name=None, ...)` does the same when neither a name nor a run ID is given.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_leaderboard_needs_no_name(shop, capsys):
    run = ml.run("mae", project=shop / "first")
    assert ml.leaderboard(project=shop / "first")["name"] == "first-units"
    assert cli.main(["leaderboard", "--project", str(shop / "first"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"][0]["run_id"] == run.run_id


def test_another_name_is_refused_in_a_folder_with_the_file(shop):
    with pytest.raises(ValueError, match="first-units.*other|other.*first-units"):
        ml.leaderboard("other", project=shop / "first")


def test_without_the_file_the_leaderboard_needs_a_name(shop):
    (shop / "first/leaderboard.yaml").unlink()
    with pytest.raises(ValueError, match="leaderboard.yaml"):
        ml.leaderboard(project=shop / "first")


def test_findings_need_no_name(shop):
    ml.run("mae", project=shop / "first")
    assert ml.findings(project=shop / "first") == ml.findings(project=shop / "first", name="first-units")
```

- [ ] **Step 2: Run them to see them fail**

Run: `.venv/bin/python -m pytest tests/project/test_folder_leaderboard.py -q -k "needs or refused or findings"`
Expected: FAIL with `leaderboard() missing 1 required positional argument: 'name'` and `Select a leaderboard or one run ID`.

- [ ] **Step 3: Implement.** In `leaderboard`, resolve the name first: the given one, else `handle.board_name()`, else raise `ValueError("Name a leaderboard, or add leaderboard.yaml to the folder of the model")`. Replace the direct path at the "rules" lookup with `handle.board_path(name)`. In `findings`, fill `name` from `handle.board_name()` when both are empty. In the CLI, `sub.add_argument("name", nargs="?")`.

- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/project tests/api tests/cli -q`. Expected: all pass.

- [ ] **Step 5: Commit** with the message `Let the leaderboard commands work with only the project`.

### Task 3: The page of a folder

**Files:**
- Modify: `src/machine_learning_lib/config/discovery.py` (`tracked_project`)
- Test: `tests/dashboard/test_dashboard.py`

**Interfaces:**
- `Tracked.folder` is the `.ml` folder of the model when the settings name no W&B project of their own (`tracking.project` is empty), and the shared one otherwise, as today.
- `Tracked.rules` holds the shared files and, after them, the `leaderboard.yaml` of every model folder that the settings list (or of the folder itself when it has its own settings). A folder file replaces a shared one with its name.

- [ ] **Step 1: Write the failing tests** next to `test_one_page_covers_the_models_that_share_a_settings_file`, with its fixtures (`client`, `add`, `page_data`, `SHARED`).

```python
def test_each_folder_writes_its_own_page(client, add, tmp_path, page_data):
    add("one", 1.0)
    (tmp_path / "mlproject.yaml").write_text(SHARED + "tracking: {provider: wandb, entity: team}\n")
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        body = dashboard(project=tmp_path / name, client=client)
        assert body["path"] == str(tmp_path / name / ".ml/dashboard.html")


def test_the_page_reads_the_rules_of_the_folder_file(client, add, tmp_path, page_data):
    add("one", 1.0)
    (tmp_path / "mlproject.yaml").write_text(
        SHARED + "tracking: {provider: wandb, entity: team, project: shop}\n"
    )
    (tmp_path / "first").mkdir()
    (tmp_path / "first/leaderboard.yaml").write_text(
        "name: units\nversion: 1\nreference: base\nnotes: Read me first.\n"
    )
    body = dashboard(project=tmp_path / "first", client=client)
    assert page_data(body["path"])["boards"][0]["rules"]["notes"] == "Read me first."
```

Check how `SHARED` names its models and what `add` uses as the W&B project before writing the first test: the fake project that `add` fills must be the one that the folder resolves to. Adjust the names in the test, not the code.

- [ ] **Step 2: Run them to see them fail.** Expected: the first fails on the path (`.ml/dashboard.html` at the root), the second on `rules` being `None`.

- [ ] **Step 3: Implement** in `tracked_project`: collect the folder files as described under Interfaces, and choose the folder from `open_project(project).results_path.parent` when `tracking.project` is empty.

- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/dashboard -q`. Expected: all pass, also `test_one_page_covers_the_models_that_share_a_settings_file`.

- [ ] **Step 5: Commit** with the message `Write the page of a model folder in that folder`.

### Task 4: The guides, and the whole suite

**Files:**
- Modify: `docs/experiments.md`, `docs/dashboard.md`, `README.md`, and the skills under `.claude/skills/` that call `ml leaderboard NAME` (`ml-orient`, `ml-findings`, `ml-results`).

- [ ] **Step 1:** Where a guide says that leaderboard files live in `leaderboards/` and that a config names one with `leaderboard: {name: ...}`, add the folder file first: `leaderboard.yaml` in the model folder, every config of the folder on it, `ml leaderboard --project FOLDER`. Keep the shared folder as the second way. Write in the plain style of the surrounding text.
- [ ] **Step 2: Run the whole suite**

Run: `.venv/bin/python -W error -m pytest -q tests`
Expected: all pass, with no new warning.

- [ ] **Step 3: Commit** with the message `Explain the leaderboard file of a model folder`.

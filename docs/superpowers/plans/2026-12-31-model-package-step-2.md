# Model package, step 2: package files and `ml package`

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A project writes a package as a small file, `ml package NAME` saves it with a copy of each model in the project's results, and `load(NAME)` opens it again as one thing with `predict`.

**Architecture:** A package file holds only `models` and `join`. `ml package` resolves each model against the results of the project that owns it, opens all of them once to check them, and saves one JSON document plus the model archives in the existing artifact tables of the results database. No table is added, so an older library still opens the database. `load` reads the document and the archives back by fingerprint and returns the `Package` of step 1.

**Tech Stack:** Python 3.11, pydantic, DuckDB, pandas, pytest.

**Spec:** [One package for all the models of a forecast](https://claude.ai/artifact/PnzkvPM89PhzHbyofJcHgc), sections "What a package is", "Where everything lives" and "Save, load, release and roll back". This plan covers step 2 of its "The order of the work". Step 1 is `docs/superpowers/plans/2026-12-29-model-package-step-1.md`.

## Global Constraints

- A package file has only `models` and `join`. It names no data, no trainer and no task. Any other key is an error.
- Package files live in `<project folder>/packages/NAME.yaml`. The folder name is fixed. Do not add a key to `mlproject.yaml`.
- `ml package` trains nothing and computes no metric.
- A package that cannot open is never saved: every model is opened once before anything is written.
- A saved package always gives the same numbers. Saving an edited file adds a version and keeps the old one. Saving an unchanged file adds nothing.
- The results database keeps its schema version. Add no table, no column and no migration, so a store written here still opens with the library on `main`.
- A model copied into a package is not thereby trusted as a model of that project: `ResultStore.is_trusted` must stay false for it.
- Touch nothing that the leaderboard design owns: `ranking/`, `evaluation/`, `tasks/`, the leaderboard file and the views. Do not edit `config/_schema.py`.
- Never write under `/Users/whatcher/github/pcfactory`. Tests use the example project of this repo.
- Keep private project names out of code, tests and docs. Say "the retail project".
- Use the shared words: metric, gate, entry, and the dataset of the leaderboard.
- Run tests with `python -W error -m pytest`. Give every new test file a name that no other test file has.
- Do not edit `docs/design.md` here. Another branch is rewriting names in it, so the design guide is brought in line with packages after that branch lands. The Python guide gets the package section.

## Review Focus

1. **A package file with a wrong shape,** such as `parameters` that is a list, a model that is a number, or an extra key like `dataset`. Expected: an error that names the file and the key, before any model is opened. Pinned in Tasks 1 and 2.
2. **The same model archive stored twice,** once by a package and once by a run of the project, in either order. Expected: both saves work and the bytes are stored once. Pinned in Task 3.
3. **A package file edited after it was saved.** Expected: `load` gives the saved version until `ml package` runs again, and then the new one. Pinned in Task 4.
4. **A name that is both a saved package and something else,** such as a file path. Expected: a name with a slash, a scheme or a file suffix is never read as a package. Pinned in Task 4.
5. **A regression that predicts on another scale than units.** Expected: the package refuses it and names the model. Pinned in Task 1.

---

### Task 1: What a file may say

**Files:**
- Modify: `src/machine_learning_lib/data/formulas.py`
- Modify: `src/machine_learning_lib/runtime/package.py`
- Test: `tests/data/test_formulas.py`, `tests/runtime/test_package.py`

**Interfaces:**
- Produces:
  - `read_join(names: Sequence[str], join: str | Mapping | None) -> tuple[Formula, dict[str, float]]` in `runtime/package.py`. It does every check that needs no model: the model names, the shape of `join`, the parameters and the names that the formula reads. `Package.__init__` calls it.
  - `Package(..., close_models: bool = False)`. When true, `close()` also closes the models that the package was given.
- Rules:
  - A number in a formula must be finite and fit in a float. `1e999` and a 400-digit number are `ValueError("Invalid formula ...")`. So is a formula too deep to read (`RecursionError`).
  - `parameters` must be a mapping of names to numbers. A list, a string or a number is a `ValueError` that says `parameters`. A number may be any real number, numpy included, but not a boolean.
  - A regression whose `output_schema.scale` is not `"original"` is refused with a `ValueError` that names the model and the scale.

- [ ] **Step 1: Write the failing tests**

In `tests/data/test_formulas.py`, add to the list of invalid formulas: `"units * 1e999"`, `"units + " + "9" * 400`, and `"-" * 2000 + "units"`.

In `tests/runtime/test_package.py`:

```python
@pytest.mark.parametrize("parameters", [[0.4], "abc", 3])
def test_parameters_must_be_a_mapping(models, parameters):
    with pytest.raises(ValueError, match="parameters"):
        Package(models={"units": models["units"]},
                join={"formula": "units * k", "parameters": parameters})


def test_numpy_numbers_are_numbers(models, rows):
    package = Package(models={"units": models["units"]},
                      join={"formula": "units * k", "parameters": {"k": np.float64(2)}})
    assert package.parameters == {"k": 2.0}


def test_a_regression_on_another_scale_is_refused(rows):
    train = made_up(60, seed=4)
    logs = fitted(ml.Regression(scale="log"), LinearRegression(), train, ["sold_before"], "units")
    with pytest.raises(ValueError, match="'logs'.*log"):
        Package(models={"logs": logs})


def test_a_package_can_close_the_models_it_was_given():
    closed = []
    model = StandIn(constant("value", 1.0))
    model.close = lambda: closed.append(True)
    with Package(models={"units": model}, close_models=True):
        pass
    assert closed == [True]


def test_read_join_needs_no_model():
    formula, parameters = read_join(("chance", "units"), {"formula": "chance * k", "parameters": {"k": 2}})
    assert formula.source == "chance * k" and parameters == {"k": 2.0}
    with pytest.raises(ValueError, match="unit"):
        read_join(("chance",), "chance * unit")
```

- [ ] **Step 2: Run them and see them fail**

Run: `.venv/bin/python -W error -m pytest tests/data/test_formulas.py tests/runtime/test_package.py -q`
Expected: the new cases fail; the old ones pass.

- [ ] **Step 3: Write the code**

- [ ] **Step 4: Run them and see them pass**

Same command. Expected: all pass.

- [ ] **Step 5: Commit** with the message `Check what a package file may say before any model is opened`.

---

### Task 2: Package files

**Files:**
- Create: `src/machine_learning_lib/config/packages.py`
- Test: `tests/project/test_package_files.py`

**Interfaces:**
- Produces:
  - `PackageFile`: a frozen dataclass with `name: str`, `path: Path`, `models: dict[str, str]` in file order, and `join: str | dict | None`.
  - `read_package_file(project: Project, name: str) -> PackageFile`.
  - `package_names(project: Project) -> list[str]`: the stems of `packages/*.yaml`, sorted.
- Rules:
  - A name is one word: letters, digits, `_`, `-` and `.`, starting with a letter or a digit, and it does not end in `.yaml`.
  - The file is read with `config._yaml.read_yaml`, so a duplicate key is an error.
  - Allowed keys: `models` and `join`. `models` is a mapping of at least one name to a text reference. `join` is a text, or a mapping with `formula` and optional `parameters`, or absent.
  - Every error is a `ConfigError` that names the file. A missing file lists the package names that exist.

- [ ] **Step 1: Write the failing tests**

Use the `example_project` fixture and `open_project`. Write the file with `Path.write_text`.

```python
def write(project, name, text):
    folder = project.root / "packages"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.yaml").write_text(text)


def test_a_package_file_has_models_and_a_join(project):
    write(project, "c", "models:\n  chance: duckdb://results/a/model\n  units: duckdb://results/b/model\n"
                        "join: 'chance * max(units, 1)'\n")
    file = read_package_file(project, "c")
    assert list(file.models.items()) == [("chance", "duckdb://results/a/model"), ("units", "duckdb://results/b/model")]
    assert file.join == "chance * max(units, 1)" and file.name == "c"
    assert package_names(project) == ["c"]


@pytest.mark.parametrize(("text", "message"), [
    ("models: {units: a}\njoin: units\ndataset: {source: x}\n", "dataset"),
    ("join: units\n", "models"),
    ("models: {}\n", "models"),
    ("models: {units: 3}\n", "units"),
    ("models: [a, b]\n", "models"),
    ("models: {units: a}\njoin: {name: x}\n", "name"),
    ("models: {units: a}\njoin: 3\n", "join"),
    ("models: {units: a}\nmodels: {units: b}\n", "models"),
])
def test_a_wrong_package_file_names_the_file_and_the_key(project, text, message):
    write(project, "bad", text)
    with pytest.raises(ConfigError, match=f"bad.yaml.*{message}"):
        read_package_file(project, "bad")


def test_a_missing_package_file_lists_the_ones_that_exist(project):
    write(project, "c", "models: {units: a}\n")
    with pytest.raises(ConfigError, match="no-such.*c"):
        read_package_file(project, "no-such")
    for name in ("../c", "c.yaml", "a b", ""):
        with pytest.raises(ConfigError, match="name"):
            read_package_file(project, name)
```

- [ ] **Step 2: Run them and see them fail.** `.venv/bin/python -W error -m pytest tests/project/test_package_files.py -q`. Expected: import error.
- [ ] **Step 3: Write `config/packages.py`.** Check the shape by hand; do not add a class to `config/_schema.py`.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** with the message `Read a package file with only its models and its join`.

---

### Task 3: Saved packages in the results

**Files:**
- Create: `src/machine_learning_lib/results/_packages.py`
- Modify: `src/machine_learning_lib/results/_artifacts.py` (`write_archive` only), `src/machine_learning_lib/results/_store.py` (three methods)
- Test: `tests/store/test_saved_packages.py`

**Interfaces:**
- Produces, on `ResultStore`:
  - `save_package(name: str, document: bytes, archives: Mapping[str, bytes]) -> tuple[int, str, bool]`: the version, the SHA-256 of the document, and whether a version was added. `archives` maps a model's SHA-256 to its bytes.
  - `read_package(name: str) -> tuple[int, bytes, dict[str, bytes]]`: the newest version, its document and its archives by SHA-256. `KeyError` if there is none.
  - `has_package(name: str) -> bool`. False when the database file does not exist.
- Storage, in the existing tables only:
  - One row of `artifacts` for the document: `run_id = "package/NAME/VERSION"`, `output_key = "package"`, `format = "json"`, `origin = "package"`.
  - One row for each archive: the same `run_id`, `output_key = "model/SHA256"`, `format = "tar.gz"`, `origin = "package"`.
  - The bytes go to `artifact_chunks` by SHA-256, through `_artifacts.write_archive`.
  - `write_archive` finds bytes that are already stored by any row with that SHA-256, not only by rows whose key is `model`.
  - Versions count from 1. Saving a document whose SHA-256 equals the newest version's returns that version and writes nothing.
  - Reading checks the size, the count and the SHA-256 of every byte string, as `_artifacts._chunks` does.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_package_is_saved_once_and_read_back(store):
    first = store.save_package("c", b'{"a":1}', {"m1": b"model one", "m2": b"model two"})   # use real sha256 keys
    assert first == (1, sha256(b'{"a":1}').hexdigest(), True)
    assert store.save_package("c", b'{"a":1}', {...}) == (1, first[1], False)
    assert store.read_package("c") == (1, b'{"a":1}', {...})
    assert store.has_package("c") and not store.has_package("d")


def test_an_edited_package_adds_a_version_and_keeps_the_old_one(store): ...
    # save twice with other documents; read_package gives version 2; the rows of version 1 are still there


def test_the_same_archive_is_stored_once_in_either_order(store, example_request, example_result, sample_archive): ...
    # 1. a package with sample_archive, then a completed run with the same archive: both work
    # 2. in a fresh store, the run first and the package second
    # in both, artifact_chunks holds the SHA-256 once, and is_trusted is true only after the run


def test_a_model_of_a_package_is_not_a_trusted_model(store, sample_archive):
    store.save_package("c", b"{}", {sha256(sample_archive).hexdigest(): sample_archive})
    assert not store.is_trusted(sha256(sample_archive).hexdigest())


def test_the_store_keeps_its_version(store): ...
    # after save_package, store_info.version equals the number of migrations before this change (3)
```

Follow `tests/store/test_store.py` for how a store and a completed run are made.

- [ ] **Step 2: Run them and see them fail.** `.venv/bin/python -W error -m pytest tests/store/test_saved_packages.py -q`
- [ ] **Step 3: Write the code.**
- [ ] **Step 4: Run them and `tests/store` and see them pass.**
- [ ] **Step 5: Commit** with the message `Save a package and its models in the results, without a new table`.

---

### Task 4: `package` and `load` by name

**Files:**
- Create: `src/machine_learning_lib/api/packages.py`
- Modify: `src/machine_learning_lib/api/results.py` (`load`), `src/machine_learning_lib/api/__init__.py`, `src/machine_learning_lib/__init__.py` (`__all__`), `src/machine_learning_lib/config/project.py` (one method)
- Test: `tests/api/test_saved_packages_api.py`

**Interfaces:**
- Consumes: Tasks 1 to 3, `api.locations.model_location` and `resolve_archive`, `runtime.load_verified`.
- Produces:
  - `SavedPackage`: a frozen dataclass with `name`, `version: int`, `sha256`, `created: bool`, `models: tuple[dict, ...]` (each with `name`, `sha256`, `size_bytes`, `project`, `run`) and `join: dict` (`formula`, `parameters`).
  - `package(name, *, project=None, isolated=True, cache_dir=None) -> SavedPackage`, also `ml.package` and `Project.package(name, **kwargs)`.
  - `load(uri, ...)` returns a `Package` when `uri` is the name of a saved package of the project. A name is a text with no `/`, no `:` and no file suffix among `.gz`, `.tar`, `.json`, `.yaml`.
- The document, as canonical JSON (sorted keys, no spaces):
  `{"schema_version": 1, "name": ..., "models": [{"name", "sha256", "size_bytes", "project", "run"}, ...], "join": {"formula": <normalised text>, "parameters": {...}}}`. `models` is a list, in file order, because the order is the order of the columns. `run` is the run ID when the reference is a run, else null. `project` is the name of the project that owns the model.
- What `package` does, in order: read the file; `read_join` on the names; resolve every reference to a verified archive of its owner; open every archive with `load_verified`; build one `Package` with `close_models=True` and close it; save. A failure at any point saves nothing.
- What `load` does for a package: read the newest version; check the document's SHA-256; verify each archive against the SHA-256 in the document; open each with `load_verified(archive, isolated=isolated, cache_dir=cache_dir)`; return `Package(models=..., join=..., close_models=True)`.

- [ ] **Step 1: Write the failing tests** (fixtures `local` and `cache` as in `tests/api/test_package_references.py`)

```python
def test_a_package_file_is_saved_and_loaded_by_name(local, cache):
    chance = local.run("example.baseline", request_id="chance")
    units = local.run("example.regression", request_id="units")
    write(local, "c", f"models:\n  chance: {chance.model_uri}\n  units: {units.model_uri}\njoin: 'chance * max(units, 1)'\n")
    saved = local.package("c", cache_dir=cache)
    assert (saved.name, saved.version, saved.created) == ("c", 1, True)
    assert [m["name"] for m in saved.models] == ["chance", "units"]
    assert [m["run"] for m in saved.models] == [chance.run_id, units.run_id]
    assert saved.join == {"formula": "chance * max(units, 1)", "parameters": {}}
    assert local.package("c", cache_dir=cache).created is False

    rows = pd.read_parquet(local.root / "data/rows.parquet").set_index("id")
    with ml.Package(models={"chance": chance.model_uri, "units": units.model_uri},
                    join="chance * max(units, 1)", project=local, cache_dir=cache) as direct:
        expected = direct.predict(rows).fields
    with local.load("c", isolated=True, cache_dir=cache) as package:
        pd.testing.assert_frame_equal(package.predict(rows).fields, expected, check_exact=True)
        opened = list(package.models.values())
    assert all(model.closed for model in opened)


def test_load_gives_the_saved_version_until_the_file_is_packaged_again(local, cache): ...
    # save with "units"; edit the file to "units * 2"; load still gives units; package again -> version 2; load gives units * 2


def test_a_package_that_cannot_open_is_not_saved(local, cache): ...
    # an unknown run, and a formula that reads a name that is no model: each raises, and has_package stays false


def test_only_a_plain_name_is_read_as_a_package(local, cache): ...
    # with a saved package "c": load("./c"), load("c.tar.gz") and load("duckdb://results/c/model") do not return a Package
```

- [ ] **Step 2: Run them and see them fail.** `.venv/bin/python -W error -m pytest tests/api/test_saved_packages_api.py -q` (minutes: run it in the background).
- [ ] **Step 3: Write the code.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit** with the message `Save a package from its file and load it by name`.

---

### Task 5: The command and the guide

**Files:**
- Modify: `src/machine_learning_lib/cli/commands.py`, `docs/python.md`
- Test: `tests/api/test_package_command.py`, `tests/runtime/test_package.py`

**Interfaces:**
- `ml package NAME --project DIR [--json]` prints the fields of `SavedPackage` as JSON. An error exits with code 2, as the other commands do.

- [ ] **Step 1: Write the failing tests**

- `test_the_command_saves_a_package`: with the `cli` helper of `tests/api/test_local_run.py` (copy it), `cli(root, "package", "c")` returns `name`, `version`, `sha256`, `models` and `join`. A second call returns `created: false`. A missing file exits with a message that names the file.
- In `tests/runtime/test_package.py`, `test_a_model_that_learns_on_a_log_scale_gives_units`: skipped without CatBoost. A `CatBoostRegressor(iterations=20, log_target=True)` fitted on `made_up` rows with `units` clipped at 0 has `output_schema.scale == "original"`, and inside a package its column equals its own `value`, which is in units (its mean is within a factor of two of the mean of the label).

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Add the command and extend the guide section** "Join saved models in a package" with: the package file, `ml package`, `project.package`, `project.load(NAME)`, what is saved, and that an edited file needs `ml package` again.
- [ ] **Step 4: Run every test.** `ML_TEST_CACHE=<a private folder> .venv/bin/python -W error -m pytest -q tests`, in the background. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Add ml package and describe package files in the guide`.

---

## Check on real models, after Task 5

This is run by hand and leaves nothing in the repo. It writes nothing in the retail project's folders.

1. Make a scratch project outside every repo, with `packages/c-no-cutoffs.yaml` that names the two saved models of the two-model design by the folder and run of the project that trained them.
2. Run `ml package c-no-cutoffs` there, then `load("c-no-cutoffs", isolated=True)`.
3. Forecast a sample of the rows of that design's saved forecast, with their inputs, and compare row by row with the saved forecast.

Report the number of rows compared and the largest difference. If the models cannot open on this machine, report the exact message.

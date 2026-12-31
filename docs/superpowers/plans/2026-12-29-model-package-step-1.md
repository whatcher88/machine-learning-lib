# Model package, step 1: the formula and `ml.Package` in Python

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ml.Package(models=..., join=...)` joins fitted or saved models in Python and returns one table with a column for each model and `value` for the final forecast.

**Architecture:** A small reader turns a join formula into a checked expression and works it out on columns with pandas, running no user code. `Package` holds opened models, asks each one for its main number in parts of rows, applies the formula and returns `Predictions`. Nothing that exists today changes: no config, task, archive or result code.

**Tech Stack:** Python 3.11, pandas, numpy, pytest. Test models use only the core scikit-learn adapters.

**Spec:** [One package for all the models of a forecast](https://claude.ai/artifact/PnzkvPM89PhzHbyofJcHgc), approved 2026-12-29 and revised twice on 2026-12-31. First, training, packaging and entering a leaderboard became three separate steps. Then it was aligned with the leaderboard design, [Scores by segment in the leaderboard](https://claude.ai/artifact/FBQr9FSJDUqWAJBAiA9o4v), under the rules in [One mini project per model](https://claude.ai/artifact/KtGk7rHFZB8nqrYKb9v5PQ). This plan covers step 1 of its "The order of the work", which neither revision changed. Steps 2 to 7 get their own plans. Step 3, `ml evaluate`, starts only after the leaderboard file of the leaderboard design is merged. It calls that design's scoring, `score_entry(board, rows, predictions)` in `evaluation/entry.py`, through `TaskContext.evaluate`. A package forecasts on the dataset of its folder's leaderboard, and nothing else names data.

## Global Constraints

- A formula accepts only these pieces: a name, a number, `+ - * /`, a leading `-`, `min(...)`, `max(...)`, `where(condition, a, b)`, and one comparison (`< <= > >= == !=`) as the condition of `where`. Everything else is a `ValueError`. Nothing is run as code.
- A name in a formula is a model of the package or a key of `parameters`.
- Each model's column holds its main number: `probability` for `binary`, `value` for `regression`, the most likely class for `multiclass`.
- The output has one column for each model, in the order given, then `value`. It has the rows that went in, in the same order.
- A row without a finite number stops the run with a `ValueError`. A missing forecast never counts as zero.
- The three cases of the spec must give these formulas the results of the retail project's own code: `units`, `chance * max(units, 1)` and `where(chance < sells_from, 0, where(size < regression_from, size, max(units, 0)))`.
- Change no existing module except the two export lists and `docs/python.md`. Saved models must keep loading.
- Touch nothing that the leaderboard design owns: `ranking/`, `evaluation/`, `tasks/`, the leaderboard file and the views. A package computes no metric.
- Use the shared words in code, tests and the guide: metric, gate, entry and the dataset of the leaderboard.
- `import machine_learning_lib` must still work without catboost, lightgbm, xgboost or torch.
- Tests train only tiny models (at most a few hundred rows).
- Run tests with `python -W error -m pytest`.

## Review Focus

1. **A missing model number hidden by `where`.** A comparison with a missing value is false, so `where(chance < 0.4, 0, units)` would pass `units` through. Expected: the run stops and names the model. Pinned in Task 2.
2. **A name in the formula that is no model and no parameter,** such as a typo. Expected: an error when the package is made, naming it, not at the first forecast. Pinned in Task 2.
3. **Rows with extra columns or columns in another order.** Expected: each model gets its own columns by name. Pinned in Task 2.
4. **A formula result that is not finite,** such as a division by zero. Expected: the run stops. Pinned in Task 2.
5. **A table with no rows.** Expected: an empty table with the right columns. Pinned in Task 2.

---

### Task 1: The reader of join formulas

**Files:**
- Create: `src/machine_learning_lib/data/formulas.py`
- Test: `tests/data/test_formulas.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `parse_formula(source: str) -> Formula`. Raises `ValueError("Invalid formula {source!r}: {reason}")`.
  - `Formula` is a frozen dataclass with `source: str` (the text as `ast.unparse` writes it) and `names: tuple[str, ...]` (every name it reads, sorted, each once).
  - `Formula.evaluate(values: Mapping[str, pd.Series | int | float]) -> pd.Series`. It returns a float64 Series on the index of the Series it was given. It raises `ValueError` if a name is missing, if no value is a Series, or if two Series have different indexes.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd
import pytest

from machine_learning_lib.data.formulas import parse_formula

ROWS = pd.DataFrame(
    {"chance": [0.25, 0.70, 0.60, 0.85], "size": [2, 2, 4, 5], "units": [1.9, 2.6, 5.2, 7.3]},
    index=pd.Index(["a", "b", "c", "d"], name="row_id"),
)
CUTOFFS = "where(chance < sells_from, 0, where(size < regression_from, size, max(units, 0)))"


@pytest.mark.parametrize(("source", "parameters", "expected"), [
    ("units", {}, [1.9, 2.6, 5.2, 7.3]),
    ("chance * max(units, 1)", {}, [0.475, 1.82, 3.12, 6.205]),
    (CUTOFFS, {"sells_from": 0.4, "regression_from": 4}, [0, 2, 5.2, 7.3]),
    (CUTOFFS, {"sells_from": 0.4, "regression_from": 5}, [0, 2, 4, 7.3]),
    ("min(units, 5)", {}, [1.9, 2.6, 5, 5]),
    ("max(units, size, 3)", {}, [3, 3, 5.2, 7.3]),
    ("-units + 1", {}, [-0.9, -1.6, -4.2, -6.3]),
    ("(chance + units) / 2 - 1", {}, [0.075, 0.65, 1.9, 3.075]),
    ("where(size == 4, 1, 0)", {}, [0, 0, 1, 0]),
    ("where(size != 4, 1, 0)", {}, [1, 1, 0, 1]),
    ("where(chance >= 0.7, 1, 0) + where(chance <= 0.25, 1, 0)", {}, [1, 1, 0, 1]),
    ("where(units > limit, limit, units)", {"limit": 3}, [1.9, 2.6, 3, 3]),
])
def test_formula_values(source, parameters, expected):
    result = parse_formula(source).evaluate({**ROWS, **parameters})
    assert result.dtype == np.float64
    pd.testing.assert_series_equal(
        result, pd.Series(expected, index=ROWS.index, dtype=float), check_names=False
    )


def test_formula_text_and_names():
    formula = parse_formula("  where( chance<sells_from ,0,units ) ")
    assert formula.source == "where(chance < sells_from, 0, units)"
    assert formula.names == ("chance", "sells_from", "units")


@pytest.mark.parametrize("source", [
    "", "units +", "__import__('os')", "units.clip(0)", "units[0]", "lambda: 1", "units ** 2",
    "units if chance else 0", "True", "'text'", "None", "units; 1", "pow(units, 2)",
    "chance and units", "not chance", "0.1 < chance < 0.9", "chance < 1", "max(units)", "min()",
    "max(units, 1, key=abs)", "max(*units)", "where(chance, 1, 0)", "where(chance < 1, 1)",
    "where(chance < 1, 1, 0, 2)", "max(chance < 1, 0)", "units + (chance < 1)", "units // 2",
    "units % 2", "+units", "[units]", "units, chance",
])
def test_invalid_formulas(source):
    with pytest.raises(ValueError, match="Invalid formula"):
        parse_formula(source)


def test_evaluate_needs_every_name_and_one_table():
    formula = parse_formula("chance * units")
    with pytest.raises(ValueError, match="units"):
        formula.evaluate({"chance": ROWS.chance})
    with pytest.raises(ValueError, match="column"):
        parse_formula("limit + 1").evaluate({"limit": 3})
    with pytest.raises(ValueError, match="same rows"):
        formula.evaluate({"chance": ROWS.chance, "units": ROWS.units.iloc[::-1]})
```

- [ ] **Step 2: Run the tests and see them fail**

Run: `python -W error -m pytest tests/data/test_formulas.py -q`
Expected: an import error for `machine_learning_lib.data.formulas`.

- [ ] **Step 3: Write `data/formulas.py`**

Parse with `ast.parse(source.strip(), mode="eval")` and walk the tree by hand, as `data/expressions.py` does. Accept `bool` nowhere, although it is an `int`. Work the tree out with numpy on float arrays: `np.minimum` and `np.maximum` folded over the arguments, and `np.where`. Wrap the result in a float64 Series on the shared index. Do not call `eval`, `exec` or `compile`.

- [ ] **Step 4: Run the tests and see them pass**

Run: `python -W error -m pytest tests/data/test_formulas.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/machine_learning_lib/data/formulas.py tests/data/test_formulas.py
git commit -m "Read join formulas without running them as code"
```

---

### Task 2: A package of opened models

**Files:**
- Create: `src/machine_learning_lib/runtime/package.py`
- Test: `tests/runtime/test_package.py`

**Interfaces:**
- Consumes: `parse_formula` and `Formula` from Task 1. `Predictions` and `PredictionSchema` from `machine_learning_lib.types`.
- Produces:
  - `Package(*, models: Mapping[str, object], join: str | Mapping[str, object] | None = None, rows_per_part: int = 200_000)`.
  - A model is any object with `predict(X, *, context=None) -> Predictions`, `input_schema`, `output_schema` and `schema`: a fitted `ml.Pipeline`, or what `ml.load` returns.
  - `join` is a formula, or `{"formula": str, "parameters": {name: number}}`. Any other key is a `ValueError`.
  - Without `join`, a package of one model uses that model's number as the forecast. A package of two or more models without `join` is a `ValueError`.
  - `Package.models: Mapping[str, object]` (read only), `Package.formula: Formula`, `Package.parameters: Mapping[str, float]`.
  - `Package.inputs: tuple[str, ...]`: the input columns of all the models, each once, in the order first seen.
  - `Package.output_schema: PredictionSchema`, with problem `"regression"` and fields `(*models, "value")`.
  - `Package.predict(X: pd.DataFrame, *, context: pd.DataFrame | None = None) -> Predictions`.
  - `Package.close()`, and `with Package(...) as package:`. Task 3 makes it close the models it opened itself. Here it closes nothing.

**Rules that the signature does not show:**
- A model name must be a Python identifier and not a keyword. It cannot be `value`, `min`, `max` or `where`, and it cannot be a key of `parameters`.
- When the package is made, each of these is a `ValueError` that names the offender: no models, a model that is not fitted, a `binary` model without the field `probability`, a `multiclass` model whose classes are not numbers, a name in the formula that is no model and no parameter, a parameter the formula does not use, a parameter that is not a finite number, a formula that uses no model, and `rows_per_part` below 1.
- `predict` gives each model `model.input_schema.select(part)`. If `model.schema["inference_context"]` lists fields, it also gives it those columns of `context`, and a missing `context` or field is a `ValueError`.
- `predict` checks that each model answers with the keys of its part, in order, and that every main number is finite. Then it applies the formula and checks that every `value` is finite. Each failure is a `ValueError`. The first two name the model.

- [ ] **Step 1: Write the failing tests**

Build the three test models once per module from 240 made-up rows with the features `stock`, `sold_before` and `price` and a column `noise` that no model uses. Fit with `ml.Trainer(seed=7).fit(...).pipeline`:

```python
CHANCE = ml.Pipeline(problem="binary", estimator=LogisticRegression())            # stock, sold_before
SIZE = ml.Pipeline(                                                               # sold_before
    problem=ml.MulticlassClassification(classes=[1, 2, 3, 4, 5]),
    estimator=RandomForestClassifier(n_estimators=10),
)
UNITS = ml.Pipeline(problem="regression", estimator=LinearRegression())           # sold_before, price
```

Make the data so that the chance crosses 0.4, the classes 4 and 5 occur and the regression is negative for some rows. Assert those three facts in the fixture, so the comparison below cannot pass by accident.

The reference is the retail project's own code, copied into the test:

```python
def project_join(parts, sells_from, regression_from):
    """join() of the retail project that first joined its models with its own code."""
    units = parts["class"].where(parts["class"] < regression_from, parts["units"].clip(lower=0))
    return units.mask(parts["chance"] < sells_from, 0)


def project_parts(models, rows):
    """predict() of the same file: the last two models skip the rows below the lowest cutoff."""
    parts = pd.DataFrame(index=rows.index)
    parts["chance"] = models["chance"].predict(rows[["stock", "sold_before"]]).probability
    kept = rows[parts["chance"] >= 0.4]
    scores = models["size"].predict(kept[["sold_before"]]).probabilities
    parts["class"] = scores.idxmax(axis=1).astype(int)
    parts["units"] = models["units"].predict(kept[["sold_before", "price"]]).value
    return parts
```

Tests, each a function of that name:

```python
def test_one_model(models, rows):
    out = Package(models={"units": models["units"]}).predict(rows)
    assert list(out.fields) == ["units", "value"]
    expected = models["units"].predict(rows[["sold_before", "price"]]).value
    pd.testing.assert_series_equal(out.value, expected, check_names=False)


def test_two_models_match_the_project(models, rows):
    package = Package(
        models={"chance": models["chance"], "units": models["units"]},
        join="chance * max(units, 1)",
    )
    chance = models["chance"].predict(rows[["stock", "sold_before"]]).probability
    units = models["units"].predict(rows[["sold_before", "price"]]).value
    out = package.predict(rows)
    pd.testing.assert_series_equal(out.value, chance * units.clip(lower=1), check_names=False)
    assert out.fields.index.equals(rows.index)


@pytest.mark.parametrize(("sells_from", "regression_from"), [(0.4, 4), (0.4, 5), (0.6, 4)])
def test_three_models_match_the_project(models, rows, sells_from, regression_from):
    package = Package(models=models, join={
        "formula": CUTOFFS,
        "parameters": {"sells_from": sells_from, "regression_from": regression_from},
    })
    out = package.predict(rows)
    assert list(out.fields) == ["chance", "size", "units", "value"]
    expected = project_join(project_parts(models, rows), sells_from, regression_from)
    pd.testing.assert_series_equal(out.value, expected.astype(float), check_names=False)
```

`models` is the mapping `{"chance": ..., "size": ..., "units": ...}` in that order, and `CUTOFFS` is the formula of Task 1.

More tests, one assertion group each:
- `test_parts_do_not_change_the_numbers`: `rows_per_part=7` gives the same `fields` as the default, compared exactly.
- `test_columns_are_taken_by_name`: the rows with reversed column order give the same `fields`. Rows without `price` raise `ValueError` matching `price`.
- `test_inputs_and_output_schema`: `package.inputs == ("stock", "sold_before", "price")`, and `package.output_schema.fields == ("chance", "size", "units", "value")` with problem `"regression"`.
- `test_no_rows`: `package.predict(rows.iloc[:0])` gives 0 rows with the four columns.
- `test_names_are_checked_when_the_package_is_made`: parametrize over the rules above. One case each: `models={}`, the name `value`, the name `max`, the name `my model`, a parameter named like a model, `join="chance * unit"`, an unused parameter, the parameter `float("nan")`, the parameter `True`, `join="1 + 1"`, `join={"name": "x"}`, two models without `join`, `rows_per_part=0`, an unfitted `ml.Pipeline`, and a multiclass pipeline fitted on the classes `["low", "high"]`.
- `test_a_missing_number_stops_the_run`: a stand-in model that returns `NaN` for one row, in `where(chance < 0.4, 0, units)`, raises `ValueError` matching `chance`. `join="units / (chance - chance)"` raises `ValueError` matching `value`.
- `test_keys_must_come_back_in_order`: a stand-in model that returns its rows reversed raises `ValueError` matching its name.
- `test_context_goes_only_to_the_models_that_ask`: a stand-in model with `schema = {"inference_context": ("region",)}` receives a frame with exactly that column. Without `context` the call raises `ValueError` matching `region`.

A stand-in model is a small class in the test file with `input_schema`, `output_schema`, `schema` and `predict`.

- [ ] **Step 2: Run the tests and see them fail**

Run: `python -W error -m pytest tests/runtime/test_package.py -q`
Expected: an import error for `machine_learning_lib.runtime.package`.

- [ ] **Step 3: Write `runtime/package.py`**

One class. Read the main number from `output_schema.problem`. For `multiclass` use `predictions.probabilities.idxmax(axis=1)`, as the project does. Cut the rows with `X.iloc[start:start + rows_per_part]` and join the parts with `pd.concat`. Do not import `machine_learning_lib.api` at module level.

- [ ] **Step 4: Run the tests and see them pass**

Run: `python -W error -m pytest tests/runtime/test_package.py tests/data/test_formulas.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/machine_learning_lib/runtime/package.py tests/runtime/test_package.py
git commit -m "Join opened models into one table of forecasts"
```

---

### Task 3: Saved models by reference, the public name and the guide

**Files:**
- Modify: `src/machine_learning_lib/runtime/package.py`
- Modify: `src/machine_learning_lib/api/__init__.py` (import and `__all__`)
- Modify: `src/machine_learning_lib/__init__.py` (`__all__` only)
- Modify: `docs/python.md` (new last section)
- Test: `tests/api/test_package_references.py`

**Interfaces:**
- Consumes: `Package` from Task 2. `machine_learning_lib.api.results.load(uri, *, project=None, isolated=False, cache_dir=None, read_object=None)`.
- Produces: `Package(*, models, join, rows_per_part=200_000, project=None, isolated=True, cache_dir=None)`, also reachable as `ml.Package`.
  - A model given as a `str` or a `pathlib.Path` is opened with `load(model, project=project, isolated=isolated, cache_dir=cache_dir)`. Import `load` inside the constructor.
  - `close()` and leaving the `with` block close the models that the package opened, and leave alone the ones it was given.
  - If opening a model or a check fails in the constructor, the models already opened are closed before the error leaves.

- [ ] **Step 1: Write the failing test**

Use the fixtures `local` and `cache` in the way of `tests/api/test_local_run.py` (copy the two fixtures into the new file).

```python
def test_saved_models_by_reference(local, cache):
    chance = local.run("example.baseline", request_id="chance")
    units = local.run("example.regression", request_id="units")
    rows = pd.read_parquet(local.root / "data/rows.parquet").set_index("id")
    with local.load(chance.model_uri, isolated=True) as one:
        probability = one.predict(rows[["visits", "price"]]).probability
    with local.load(units.model_uri, isolated=True) as two:
        value = two.predict(rows[["visits", "price"]]).value

    with ml.Package(
        models={"chance": chance.model_uri, "units": units.model_uri},
        join="chance * max(units, 1)",
        project=local,
        cache_dir=cache,
    ) as package:
        out = package.predict(rows)
        opened = dict(package.models)
    assert list(out.fields) == ["chance", "units", "value"]
    pd.testing.assert_series_equal(out.value, probability * value.clip(lower=1), check_names=False)
    assert all(model.closed for model in opened.values())


def test_given_models_stay_open_and_a_failed_package_closes_what_it_opened(local, cache):
    units = local.run("example.regression", request_id="units")
    with local.load(units.model_uri, isolated=True) as given:
        with ml.Package(models={"units": given}, join="units"):
            pass
        assert not given.closed
        with pytest.raises(ValueError, match="missing_model"):
            ml.Package(
                models={"units": units.model_uri},
                join="units * missing_model",
                project=local,
                cache_dir=cache,
            )
```

`example.baseline` has a step after its estimator, so this also proves that a binary model gives its `probability` and not its other fields.

- [ ] **Step 2: Run the test and see it fail**

Run: `python -W error -m pytest tests/api/test_package_references.py -q`
Expected: `AttributeError` for `ml.Package`.

- [ ] **Step 3: Add the references, the exports and the guide section**

Add `"Package"` to both `__all__` lists in alphabetical place, and `from ..runtime.package import Package` to `api/__init__.py`. Leave `runtime/__init__.py` as it is.

Add this section at the end of `docs/python.md`, with the heading `## Join saved models in a package`:
- One opening sentence: a package joins the numbers of several models with a formula and returns one table.
- The `ml.Package(...)` call for two models, with `chance * max(units, 1)`, and the three lines that read `out.fields`, `out.value` and `package.inputs`.
- The table of what a formula can use, from the spec.
- Three short points: each column is the model's main number, a row without a number stops the run, and a model given by reference opens in its own process and is closed with the package.
- One closing sentence: package files, `ml package` and `ml evaluate` come in the next steps.

- [ ] **Step 4: Run every test**

Run: `python -W error -m pytest -q tests`
Expected: all pass, with no new warnings.

- [ ] **Step 5: Commit**

```bash
git add src/machine_learning_lib docs/python.md tests/api/test_package_references.py
git commit -m "Open the models of a package by reference and export ml.Package"
```

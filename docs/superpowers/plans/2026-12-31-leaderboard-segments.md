# The scores by segment of a leaderboard — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A leaderboard file with a `segments` block scores every entry in each segment, in the job, and `ml segments` shows the leaderboard by segment and one entry opened.

**Architecture:** A segment is a name and a condition. `score_entry` scores the segments right after the metrics, on all the rows of the scored partition, with the code that scores `evaluation.segments` today, and returns them as the `segments` table of the run. When a run is saved, the rows of that table are also written to one small table of the result store, `segment_scores`, keyed by the run and by a digest of the segments. `ml segments` and the gates on a segment read only that table. When the `segments` of the file change, `ml segments` scores the saved predictions of each entry again and adds rows; a finished run never changes.

**Tech Stack:** Python 3.11, pandas, DuckDB, pydantic, pytest. Tests run with warnings as errors.

**Spec:** `docs/superpowers/specs/2026-12-29-leaderboard-segments-design.md`, sections "Segments", "Gates and ties", "Commands and views" and step 3 of "Steps". This plan is the first of two for that step. The second one builds the W&B record of a report and the views of the page (see "Left for later").

**Words:** "a board" is a leaderboard file with a `metrics` block. "The old shape" is a leaderboard file without one. "The rows that count" are the rows of the scored partition that meet `metrics.where`.

## Where this plan leaves the wording of the spec

The spec was written before the code of step 2 existed. Four of its sentences are built in a simpler way. Each is a ruling of this plan.

- **One table, not two.** The spec names `segment_reports` and `segment_scores`. This plan has only `segment_scores`. A report exists when it has rows. A report that could not be scored is not saved: `ml segments` tries again at each call and shows the reason.
- **The digest has no rows fingerprint.** The spec says `digest({format: 2, segments, rows fingerprint})`. A report is keyed by the run and the digest, and the rows of a run never change, so the digest is `digest({format: 2, segments})`. It is computed from the file alone, so `ml leaderboard` reads no data to know it.
- **The run table has the columns of today's `segments` table.** The spec lists `rows, actual, predicted, metric, value`. The run table keeps every column that `evaluation.segments` writes today and adds `actual` and `predicted`. So folds, charts, `ml compare` and `read_table(..., dimension=)` read it unchanged.
- **`ml segments` scores again only the built-in metrics.** It runs outside the locked environment of a run, where the metrics of a project may not import. A board that lists a metric of the project is scored by segment in the run only.

## The seam for `ml evaluate`

The package session calls these. This plan changes them in two additive ways and in no other way.

```python
# src/machine_learning_lib/types/requests.py — one new field, last, with a default
@dataclass(frozen=True)
class BoardSpec:
    ...
    auxiliary: tuple[str, ...] = ()
    segments: tuple[tuple[str, str], ...] = ()   # (name, condition), in the order of the file

# src/machine_learning_lib/evaluation/entry.py — same signature
def score_entry(board, rows, predictions, *, registry=None, positive_class=None, threshold=SELECT) -> Report
# With board.segments, the report also has tables["segments"] (Task 1). rows must hold the columns
# that the conditions read: board_rows(board, split) with columns=None has them all.
def segment_definition(segments) -> str        # the digest of the segments of a file
def segment_columns(board) -> tuple[str, ...]  # the columns that the conditions of the segments read
```

An entry saved through `ResultStore.persist` or `import_run` gets its report saved with it (Task 3), so an entry of `ml evaluate` needs nothing more.

## Global Constraints

- A folder with a leaderboard of the old shape, or with no leaderboard, gives exactly what it gives today: numbers, plans, fingerprints, comparison keys, error messages, and the tables of a run with their columns. `evaluation/segments.py`, `tasks/aggregation.py` and `ranking/rules.py` are shared with it: every change there is an optional argument or a branch that it never takes.
- A board without `segments` gives exactly what it gives at commit `faa374b`: the same plan, the same request digest, the same fingerprints. Task 1 pins this before any code changes.
- `segments`, `gates`, `tie_within` and `notes` can change at any time. They never enter `fingerprints.evaluation`, `fingerprints.scoring` or the comparison key.
- A finished run never changes. A report scored later is saved beside it in `segment_scores`.
- A problem in the segments never loses a run and never breaks a ranking. In a run it becomes a warning and the run has no `segments` table. In `ml segments` and `ml leaderboard` the entry is shown with the reason.
- `BoardSpec`, `board_rows` and `score_entry` change only as "The seam" says.
- Nothing under `src/machine_learning_lib/pipeline/` or `src/machine_learning_lib/artifacts/` changes.
- The repository is public. Tests and guides use small made-up rows.
- Every existing test stays green. Run tests with `ML_TEST_CACHE=<the cache dir> .venv/bin/python -W error -m pytest -q <paths>`. Never edit a file under `src/` while a test run is going. No AWS.

## Review Focus

1. **A segment and `metrics.where` disagree.** A segment keeps the rows that `where` leaves out. Expected: the segment is scored on all its rows of the partition. Test in Task 1 (`dear`).
2. **A segment with no rows, or whose answer adds up to zero.** Expected: `status` is `undefined` with a reason, never an error; a gate on it fails with `value: None`. Tests in Tasks 1 and 4.
3. **A condition on a column with empty cells, or a column that is all empty.** Expected: a row with an empty cell is in no segment that compares it, and the condition is bound to the types of the file, as `where` is. Test in Task 1.
4. **The file changes after the runs.** Expected: `ml leaderboard` shows `not scored yet` for every entry and fails no gate on a segment; `ml segments` scores from the saved predictions and trains nothing; a second call scores nothing. Tests in Tasks 4 and 6.
5. **An entry that cannot be scored again**: it saved no predictions, it is a mean of folds, or the board lists a metric of the project. Expected: the other entries are shown and this one is listed with its reason. Tests in Task 5.

## File Structure

- `src/machine_learning_lib/types/requests.py`: `BoardSpec.segments`.
- `src/machine_learning_lib/evaluation/segments.py`: `segment_table` gets three optional arguments.
- `src/machine_learning_lib/evaluation/entry.py`: `segment_definition`, `segment_columns`, the segments in `score_entry`, `saved_predictions`.
- `src/machine_learning_lib/tasks/aggregation.py`: `summarize_segments` keeps `actual` and `predicted`.
- `src/machine_learning_lib/config/_identity.py`, `config/_board.py`: the segments in the request.
- `src/machine_learning_lib/backends/planning.py`, `tasks/context.py`: the columns of the segments reach the scoring.
- `src/machine_learning_lib/results/_segments.py` (new) and `results/_store.py`: the table `segment_scores`.
- `src/machine_learning_lib/ranking/rules.py`, `api/experiments.py`: gates on a segment, the name and the kind of an entry.
- `src/machine_learning_lib/api/segments.py` (new), `cli/experiments.py`, `api/__init__.py`, `machine_learning_lib/__init__.py`: `ml segments`.
- Tests: `tests/evaluation/test_entry.py`, `tests/evaluation/test_segments.py`, `tests/project/test_leaderboard_blocks.py`, `tests/store/test_segment_scores.py` (new), `tests/api/test_segment_reports.py` (new), `tests/contracts/test_package_layout.py`.

The made-up rows used below are the fixtures that exist today.
- `tests/evaluation/test_entry.py`: test rows `t1` (units 4, stock 5, price 2), `t2` (units 0, stock empty, price 3), `t3` (units 6, stock 5, price 1), `t4` (units 10, stock 0, price 4); `FORECAST` gives t1 3, t2 9, t3 5, t4 0; the fixture `board` has `where="stock > 0"` and the metrics `rmse`, `bias`, `wape`.
- `tests/project/test_leaderboard_blocks.py`: test rows `t1..t6` with units `4, 0, 6, 10, 2, 0`, stock `5, 5, 5, 5, 0, 5`; the config `low` forecasts `3, 0, 5, 8, 9, 0` and `even` forecasts `6, 0, 4, 10, 2, 0`; `BOARD` has `where: stock > 0`, the segment `empty_shelf: stock <= 0` (only `t5`), a gate on `bias` and a gate on `bias` in `empty_shelf` between -0.5 and 0.5. On the rows that count: `low` has rmse `sqrt(6/5)`, bias `-0.2`, wape `0.2`, actual 20, predicted 16; `even` has rmse `sqrt(8/5)`, bias `0`, wape `0.2`. In `empty_shelf`: `low` has rmse 7, bias 3.5, wape 3.5, actual 2, predicted 9; `even` has rmse 0, bias 0, wape 0, predicted 2.

---

### Task 1: The segments in the one scoring

**Files:**
- Modify: `src/machine_learning_lib/types/requests.py` (`BoardSpec`)
- Modify: `src/machine_learning_lib/evaluation/segments.py` (`segment_table`)
- Modify: `src/machine_learning_lib/evaluation/entry.py`
- Modify: `src/machine_learning_lib/tasks/aggregation.py` (`summarize_segments`)
- Modify: `src/machine_learning_lib/config/_identity.py` (`request_body`), and the place where a request is restored from a plan, if a tuple of pairs does not come back as tuples
- Test: `tests/evaluation/test_entry.py`, `tests/evaluation/test_segments.py`, `tests/project/test_leaderboard_blocks.py`

**Interfaces:**
- Produces: `BoardSpec.segments: tuple[tuple[str, str], ...] = ()`, the last field.
- Produces: `segment_definition(segments: Iterable[tuple[str, str]]) -> str`: the sha256, in hexadecimal, of `json.dumps({"format": 2, "segments": dict(segments)}, sort_keys=True, separators=(",", ":"))`.
- Produces: `segment_columns(board: BoardSpec) -> tuple[str, ...]`: the columns that the conditions of `board.segments` read, sorted, bound to `board_schema(board.uri)`. `()` without segments.
- Produces: `score_entry` returns `tables["segments"]` when `board.segments` is not empty. It is the long table that `segment_table` writes today, with:
  - one group of rows with `dimension == "all"`, `label == "all"`, `is_reference == True`: the rows that count, with the metrics of the report;
  - one group per segment with `dimension == "segment"`, `label == <name>`, scored on all the rows of `rows` that meet the condition, whatever `where` says;
  - two more columns, `actual` and `predicted`: the sum of the answer, and the sum of `value` (or of `probability` when the predictions have no `value`). Both are None when the predictions have neither;
  - `definition_digest == segment_definition(board.segments)`, `population_rows == len(rows)`.
- Produces: `segment_table(batch, predictions, segments, definitions, overall, score, *, reference=None, schema=None, totals=None)`. `reference` is the `(batch, predictions)` of the reference row when it is not the whole batch. `schema` are the types to bind the conditions to, in place of the inferred ones. `totals(batch, predictions) -> dict` gives more columns for every row. Left out, the table is the one of today, column for column.
- Produces: `summarize_segments` keeps `actual` (of the first fold) and `predicted` (the mean of the folds) when the frames have them, and is unchanged when they do not.
- Produces: `request_body` leaves `segments` out of `body["board"]` when it is empty.

- [ ] **Step 1: Pin today's behaviour, before any change.** In `tests/project/test_leaderboard_blocks.py` add `test_a_board_without_segments_keeps_its_plan`: write `BOARD` without its `segments` and without its gate on a segment, plan `low` with `scored(...)`, and assert the literal values of `plan["fingerprints"]` (every key) and of the request digest that the result store keeps (`results/_store.py`, the function that digests the request body with the plan). Print them once on the unchanged code and write them in the test. In `tests/evaluation/test_segments.py` add an assertion of the exact list of columns of an old `segments` table, read from the unchanged code. Run both: they pass.
- [ ] **Step 2: Write the failing tests** in `tests/evaluation/test_entry.py`:

```python
SEGMENTS = (("empty_shelf", "stock <= 0"), ("dear", "price >= 3"), ("none", "price > 9"))


def test_the_segments_are_scored_on_all_the_rows_of_the_partition(board):
    board = replace(board, segments=SEGMENTS)
    report = score_entry(board, board_rows(board, "test"), FORECAST)
    assert report.scalars["rmse"] == pytest.approx(1.0)  # where still decides the metrics
    table = report.tables["segments"]
    assert set(table["definition_digest"]) == {segment_definition(SEGMENTS)}
    assert set(table["population_rows"]) == {4}
    got = {
        (r.dimension, r.label, r.metric): (r.rows, r.actual, r.predicted, r.value, r.status)
        for r in table.itertuples()
    }
    assert got["all", "all", "rmse"] == (2, 10.0, 8.0, pytest.approx(1.0), "ok")
    assert got["all", "all", "bias"][3] == pytest.approx(-0.2)
    assert got["segment", "empty_shelf", "rmse"] == (1, 10.0, 0.0, pytest.approx(10.0), "ok")
    assert got["segment", "empty_shelf", "bias"][3] == pytest.approx(-1.0)
    # t2 has no stock on record and t4 has none: where leaves both out, the segment keeps them.
    assert got["segment", "dear", "rmse"] == (2, 10.0, 9.0, pytest.approx(90.5**0.5), "ok")
    assert got["segment", "dear", "wape"][3] == pytest.approx(1.9)
    assert got["segment", "none", "rmse"][0] == 0 and got["segment", "none", "rmse"][4] == "undefined"
    assert table.loc[table["dimension"] == "all", "is_reference"].all()
    assert "segments" not in score_entry(replace(board, segments=()), board_rows(board, "test"), FORECAST).tables


def test_a_problem_in_the_segments_does_not_lose_the_metrics(board):
    board = replace(board, segments=SEGMENTS)
    with pytest.warns(UserWarning, match="The segments of units were not scored"):
        report = score_entry(board, board_rows(board, "test", columns=()), FORECAST)  # no price column
    assert report.scalars["rmse"] == pytest.approx(1.0) and "segments" not in report.tables


def test_the_columns_and_the_digest_of_the_segments(board):
    assert segment_columns(replace(board, segments=SEGMENTS)) == ("price", "stock")
    assert segment_columns(board) == ()
    assert segment_definition(SEGMENTS) == segment_definition(reversed(SEGMENTS))
    assert segment_definition(SEGMENTS) != segment_definition(SEGMENTS[:2])
```
  Add four more cases, in the style of the tests around them:
  - a segment whose answer adds up to zero (`("unknown", "stock is None")`, only `t2`): `rmse` is 9.0, and `bias` and `wape` are `undefined` with a reason;
  - a condition on a column that is all empty: copy the case that step 2 has for `where` on such a column, and use it as a segment;
  - an answer typed `bool` with a `probability` column: `actual` is the number of true rows and `predicted` the sum of the chances; a class matrix alone: both are None;
  - `summarize_segments` on two frames with `actual` and `predicted` keeps `actual` and gives the mean of `predicted`.
- [ ] **Step 3: Run** `tests/evaluation/test_entry.py tests/evaluation/test_segments.py -q`. Expected: the new tests fail (`BoardSpec` has no `segments`), the pins pass.
- [ ] **Step 4: Implement.** In `score_entry`, after the report of the rows that count, score the segments inside one `try`: bind the metrics once, take the threshold of the report when a metric selects one (as `evaluate` in `evaluation/scoring.py` does), and call `segment_table` on a batch of all the rows with `segments={"segment": dict(board.segments)}`, `reference=` the rows that count, `schema=` the types of `rows.attrs["types"]` (the inferred ones when the frame has none) and `totals=` the two sums. Any exception there becomes `warnings.warn(f"The segments of {board.name} were not scored: {exc}")` and the report is returned without the table. The classes of a class matrix keep the sorted order that the function already gives them.
- [ ] **Step 5: Run** `tests/evaluation tests/project/test_leaderboard_blocks.py tests/project/test_config.py -q`. Expected: all pass, the pins of Step 1 with their values untouched.
- [ ] **Step 6: Commit** with the message `Score the segments of a leaderboard with its metrics`.

### Task 2: The segments through a run

**Files:**
- Modify: `src/machine_learning_lib/config/_board.py` (`scoring_board`)
- Modify: `src/machine_learning_lib/backends/planning.py` (`on_board`)
- Modify: `src/machine_learning_lib/tasks/context.py` (`_score_on_board`, `evaluate`)
- Test: `tests/project/test_leaderboard_blocks.py`

**Interfaces:**
- Consumes: `BoardSpec.segments`, `segment_columns(board)`, the table of Task 1.
- Produces: the request of a config on a board has `board.segments == tuple(file["segments"].items())`, and `plan["board"]["segments"]` holds them.
- Produces: the result of every task that scores a board with segments has the table `segments` (and `fold_segments` for a task with folds), with `split`, `point_id` and `fold` as today.
- Produces: `evaluate(batch, predictions, *, include_segments=True)` scores no segments on a board when a caller passes `include_segments=False`.

- [ ] **Step 1: Write the failing tests:**

```python
def segment_rows(table):
    """The rows of a segments table by group and metric."""
    return {(r.dimension, r.label, r.metric): r for r in table.itertuples()}


def test_a_run_scores_the_segments_of_its_leaderboard(blocks):
    plan, result, _ = scored(blocks, "low")
    assert [list(pair) for pair in plan["board"]["segments"]] == [["empty_shelf", "stock <= 0"]]
    rows = segment_rows(result.tables["segments"])
    whole, shelf = rows["all", "all", "rmse"], rows["segment", "empty_shelf", "bias"]
    assert (whole.rows, whole.actual, whole.predicted, whole.split) == (5, 20.0, 16.0, "test")
    assert whole.value == pytest.approx((6 / 5) ** 0.5)
    assert (shelf.rows, shelf.actual, shelf.predicted) == (1, 2.0, 9.0) and shelf.value == pytest.approx(3.5)
    assert result.metrics["test/rmse"] == pytest.approx((6 / 5) ** 0.5)
```
  Add three more, in the style of the tests around them:
  - a run with `score_on: validation` has the table with `split == "validation"`; `empty_shelf` has no rows there and is `undefined`;
  - a task with folds on the board (copy the config of the fold tests of this file) has `segments` with `value`, `std`, `valid_folds`, `actual` and `predicted`, and `fold_segments`;
  - the comparison key and `plan["fingerprints"]["evaluation"]` and `["scoring"]` of `low` are the same with the `segments` block, without it, and with another condition in it. The test `test_how_the_file_reads_the_ranking_is_not_in_the_fingerprints` must pass unchanged.
- [ ] **Step 2: Run** `tests/project/test_leaderboard_blocks.py -q`. Expected: the new tests fail with `KeyError: 'segments'`.
- [ ] **Step 3: Implement.** `scoring_board` passes `segments=tuple(board.segments.items())`. `on_board` reads the rows with `columns=segment_columns(board)` and puts in the context of the scoring batch the columns of `where` and of the segments, with `attrs["types"]`; the rows fingerprint of the plan still reads only `required_columns`. `_score_on_board` gets the board without segments when its caller asked for none.
- [ ] **Step 4: Run** `tests/project tests/evaluation tests/cloud -q`. Expected: all pass, the pin of Task 1 untouched.
- [ ] **Step 5: Commit** with the message `Carry the segments of a leaderboard through a run`.

### Task 3: The saved reports

**Files:**
- Create: `src/machine_learning_lib/results/_segments.py`
- Modify: `src/machine_learning_lib/results/_store.py` (`persist`, `import_run`, two new methods)
- Test: `tests/store/test_segment_scores.py` (new)

**Interfaces:**
- Consumes: the run table `segments` of a board run, and `plan["board"]["segments"]`.
- Produces: the table `segment_scores(run_id, definition, segment, rows, actual, predicted, metric, value, status, reason, created_at)`, created with `CREATE TABLE IF NOT EXISTS` by the first write, inside the write transaction, in the way of `ranking/ledger.py`. `segment` is NULL for the rows that count. It is outside the store version: no migration.
- Produces: `ResultStore.save_segment_scores(run_id: str, table: pd.DataFrame) -> None`: `table` is a `segments` table of Task 1 with one `definition_digest`. It replaces the rows of that run and definition.
- Produces: `ResultStore.segment_scores(run_ids: Sequence[str], definition: str) -> pd.DataFrame`, with the columns above and no row for a run without a report. An empty frame when the table does not exist yet. It writes nothing.
- Produces: `persist` and `import_run` save the report of a run in the same transaction as the run, when its plan has `board.segments` and its result has the table `segments`. A run of the old shape writes nothing there, whatever its `segments` table holds.

- [ ] **Step 1: Write the failing tests** in `tests/store/test_segment_scores.py`, with the fixtures of `tests/store/test_store.py`:
  - a store with no report: `segment_scores(["a"], "d")` is empty and creates no table (`ml db schema` shows none);
  - `save_segment_scores` then `segment_scores`: the rows of the definition come back, `segment` is None for the reference group and the name for a segment, `value` None stays None; a second save of the same run and definition replaces the rows; another definition of the same run is kept beside it;
  - a board run saved through `persist` has its rows; the same run brought in through `import_run` into an empty store has them too;
  - a run of the old shape with `evaluation.segments` saves none, also when one of its dimensions is named `segment`;
  - a store written by this code still opens with `results._database.connection` as before: the store version is unchanged.
- [ ] **Step 2: Run** `tests/store/test_segment_scores.py -q`. Expected: fail, `ResultStore` has no `segment_scores`.
- [ ] **Step 3: Implement** `results/_segments.py` with `save(db, run_id, table)` and `read(db, run_ids, definition)`, and call `save` from `persist` and `import_run`. A fold run saves its summarized table (the mean).
- [ ] **Step 4: Run** `tests/store tests/project/test_leaderboard_blocks.py tests/cloud -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Save the scores by segment of a run beside it`.

### Task 4: The gates on a segment, and the name and the kind of an entry

**Files:**
- Modify: `src/machine_learning_lib/ranking/rules.py` (`judge`)
- Modify: `src/machine_learning_lib/api/experiments.py` (`leaderboard` and its helper for blocks)
- Test: `tests/api/test_blocks.py`, `tests/project/test_leaderboard_blocks.py`, `tests/ranking/` (the tests of `judge`)

**Interfaces:**
- Consumes: `ResultStore.segment_scores`, `segment_definition`, `Project.blocks(name)`.
- Produces: `judge(spec, metric, ranked, *, barred=None)`. `barred` has one true or false per ranked row: a barred row is left out of the best and of the tie, as a row that fails a check is. Left out, the answer is the one of today.
- Produces: for a board at the version of its file, `ml leaderboard` gives:
  - `rules.gates`: the gates as the file writes them. No `status` on a rule any more;
  - on every ranked entry, `name` (the config name) and `kind`: `saved forecast` when the estimator of its plan is `finished_forecast`, else `model`. Read the estimator names of all the entries with one query, not one plan at a time;
  - on every ranked entry, when the file has segments, `segments`: `scored` when the entry has a report of `segment_definition(file segments)`, else `not scored yet`;
  - `failed_gates`: the items of today, and for a gate on a segment `{"metric", "segment", "value", "min", "max"}`, read from the report. An entry that is `not scored yet` fails no gate on a segment. A gate on a segment where the metric is undefined fails with `value: None`;
  - `tied_for_first` leaves out an entry that fails a gate on a segment.
- Produces: the answer for a file of the old shape, and for another version than the file's, is the one of today, key for key.

- [ ] **Step 1: Write the failing tests.** In `tests/project/test_leaderboard_blocks.py`, a test that runs `low` and `even` on `BOARD` with `ml.run`, as the last test of the file does, and asserts on `ml.leaderboard(project=...)`:

```python
    low, even = entries  # low ranks first: it has the lower rmse on the rows that count
    assert (low["name"], low["kind"], low["rank"], low["segments"]) == ("low", "saved forecast", 1, "scored")
    assert low["failed_gates"] == [
        {"metric": "bias", "value": pytest.approx(-0.2), "min": -0.1, "max": 0.1},
        {"metric": "bias", "segment": "empty_shelf", "value": pytest.approx(3.5), "min": -0.5, "max": 0.5},
    ]
    assert even["failed_gates"] == [] and even["segments"] == "scored"
    assert all("status" not in gate for gate in board["rules"]["gates"])
    # The file gets one more segment: no run has a report of it yet.
    write(shop, "leaderboard.yaml", {**BOARD, "segments": {**BOARD["segments"], "full": "stock >= 5"}})
    low, even = ml.leaderboard(project=shop)["entries"]  # the key that the last test of the file reads
    assert low["segments"] == even["segments"] == "not scored yet"
    assert low["failed_gates"] == [{"metric": "bias", "value": pytest.approx(-0.2), "min": -0.1, "max": 0.1}]
```
  Change the assertion of the last test of the file that expects `"status": "not scored yet"` on a rule. In `tests/api/test_blocks.py` add cases with a hand-built board and rows: a gate on a segment with only `min`; an undefined metric in a segment; two entries within `tie_within` where the first fails a gate on a segment, so the tie is measured from the second. In the tests of `judge`: `barred` left out gives today's answer for the cases that exist, and a barred first row moves the best to the second.
- [ ] **Step 2: Run** the three test paths. Expected: fail with `KeyError: 'name'`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/project tests/api tests/ranking tests/dashboard -q`. Expected: all pass. The dashboard calls `judge` without `barred` and shows what it shows today.
- [ ] **Step 5: Commit** with the message `Read the gates on a segment from the saved scores`.

### Task 5: Score the saved predictions again

**Files:**
- Modify: `src/machine_learning_lib/evaluation/entry.py` (`saved_predictions`)
- Create: `src/machine_learning_lib/api/segments.py` (`ensure_reports`)
- Test: `tests/evaluation/test_entry.py`, `tests/api/test_segment_reports.py` (new)

**Interfaces:**
- Consumes: `score_entry`, `board_rows`, `segment_columns`, `segment_definition`, `ResultStore.segment_scores`, `save_segment_scores`, `get_plan`, `get_run(...).table("predictions")`.
- Produces: `saved_predictions(table: pd.DataFrame, board: BoardSpec) -> Predictions`: the fields are the columns whose name does not start with `probability.`; the class matrix is made of the others, with the prefix removed and the names turned into the type of the answer (`label_dtype`: `"True"` and `"False"` become true and false, never `bool(text)`).
- Produces: `ensure_reports(handle, store, name: str | None, run_ids: Sequence[str]) -> dict[str, str]`: scores, from the saved predictions, every run of `run_ids` that has no report of the current definition of the file, saves each with `save_segment_scores`, and returns the reason for each run that it could not score. It trains nothing and changes no run.
  - The board of a run is the one of its plan, with the segments of the file today and the rows file of the file today, found as planning finds it (an `s3://` address through the same cache).
  - The rows are read once for all the runs: `board_rows(board, "test", columns=segment_columns(board))`.
  - The metrics are looked up in the built-in registry only. When the board lists a metric that is not built in, no run is scored, and each one gets the reason `"<metric> is a metric of the project: its segments are scored in a run"`.
  - A run without a `predictions` table: `"the run saved no predictions"`.
  - A run with folds (its predictions have a `fold` level): each fold is scored and the report holds the mean of `value` and of `predicted`. With a metric that selects a threshold it is not scored: `"a run with folds and a threshold metric is scored by segment in a run"`.
  - A run with one fit and a metric that selects a threshold: the threshold is the one of its `operating_points` table.
  - A warning or an error of `score_entry` for one run is the reason of that run. The others are still scored.

- [ ] **Step 1: Write the failing tests.** In `tests/evaluation/test_entry.py`: `saved_predictions` on a regression table (only `value`), a binary one (`probability`), and a class matrix with whole-number classes and with true/false classes; each scores through `score_entry` to the numbers that the same `Predictions` built by hand gives. In `tests/api/test_segment_reports.py`, with the fixtures `shop` and `blocks` of `tests/project/test_leaderboard_blocks.py` (import them, or move them to a `conftest.py` of `tests/` if two files need them):
  - `low` and `even` are run on `BOARD`; the file gets `full: stock >= 5`; `ensure_reports` returns `{}` and the store has, for the new definition, `full` with rmse `sqrt(6/5)` for `low` and `sqrt(8/5)` for `even`, and `empty_shelf` as before; the metrics and the tables of the two runs are byte for byte what they were;
  - a second call scores nothing: patch `score_entry` to raise and call again;
  - a run whose predictions table is gone, a board with a metric of the project (use the example project of `tests/`, or a hand-built plan), and a fold run: each gives its reason, and a healthy run beside it is scored.
- [ ] **Step 2: Run** the two test files. Expected: fail on the imports.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/evaluation tests/api tests/store -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Score the saved predictions of an entry in new segments`.

### Task 6: `ml segments`

**Files:**
- Modify: `src/machine_learning_lib/api/segments.py` (`segments`), `src/machine_learning_lib/api/__init__.py`, `src/machine_learning_lib/__init__.py`
- Modify: `src/machine_learning_lib/cli/experiments.py` (`COMMANDS`, `arguments`)
- Test: `tests/api/test_segment_reports.py`, `tests/contracts/test_package_layout.py`

**Interfaces:**
- Consumes: `leaderboard(...)` of Task 4 for the ranked entries, `ensure_reports`, `ResultStore.segment_scores`.
- Produces: `segments(name=None, *, project=None, metric=None, entry=None) -> dict` and the command `ml segments [NAME] --project P [--metric M] [--entry NAME]...`. It first calls `ensure_reports` for the ranked entries of the current version.
- Produces, without `entry`, the leaderboard by segment for one metric (the primary, or `metric`):

```python
{"leaderboard": "units", "version": 1, "metric": "rmse", "direction": "min",
 "definition": "<digest>", "segments": {"empty_shelf": "stock <= 0", "full": "stock >= 5"},
 "entries": [
   {"rank": 1, "run_id": "...", "name": "low", "kind": "saved forecast",
    "all": {"value": 1.0954, "rows": 5, "best": True, "tied": False},
    "segments": {"empty_shelf": {"value": 7.0, "rows": 1, "best": False, "tied": False},
                 "full": {"value": 1.0954, "rows": 5, "best": True, "tied": False}}},
   {"rank": 2, "run_id": "...", "name": "even", "kind": "saved forecast",
    "all": {"value": 1.2649, "rows": 5, "best": False, "tied": False},
    "segments": {"empty_shelf": {"value": 0.0, "rows": 1, "best": True, "tied": False},
                 "full": {"value": 1.2649, "rows": 5, "best": False, "tied": False}}}],
 "not_scored": []}
```
  `best` marks the best value of a column, by the direction of the metric. `tied` marks the others within `tie_within` of it, with the rule of `judge`: `abs(value - best) <= tie_within * abs(best)`. A metric without a direction, such as `bias`, has `"direction": None` and no entry is marked. An undefined value is None and is never best. `not_scored` lists `{"run_id", "name", "reason"}`; such an entry is not in `entries`.
- Produces, with `entry`, each named entry opened, in the order given:

```python
{"leaderboard": "units", "version": 1, "definition": "<digest>", "metrics": ["rmse", "bias", "wape"],
 "segments": {"empty_shelf": "stock <= 0", "full": "stock >= 5"},
 "entries": [
   {"rank": 1, "run_id": "...", "name": "low", "kind": "saved forecast",
    "all": {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"rmse": 1.0954, "bias": -0.2, "wape": 0.2}},
    "segments": {"empty_shelf": {"rows": 1, "actual": 2.0, "predicted": 9.0,
                                 "metrics": {"rmse": 7.0, "bias": 3.5, "wape": 3.5}},
                 "full": {...}}}],
 "not_scored": []}
```
  An entry is named by its run ID, or by its config name, which means the best ranked entry of that config.
- Produces these refusals, each a `ValueError` that the command prints: a leaderboard of the old shape (`"Segments are set in a leaderboard file with a metrics block"`); a file without `segments`; a `metric` that the leaderboard does not list, with the list; an `entry` that is not ranked, with the names that are; `metric` together with `entry`.

- [ ] **Step 1: Write the failing tests** in `tests/api/test_segment_reports.py`, on the two runs of Task 5 after the file got `full`: the two answers above, with `pytest.approx` for the values; `metric="bias"` gives `direction` None and no mark; `entry=["even", "low"]` keeps that order; an entry by run ID; the five refusals; the command line (`cli.main(["segments", "--project", ..., "--entry", "low"])` with `capsys`, as `tests/project/test_folder_leaderboard.py` does) prints the same answer as JSON, with no NaN. After the call, `ml.leaderboard` shows `segments: scored` for both entries.
- [ ] **Step 2: Run** `tests/api/test_segment_reports.py tests/contracts -q`. Expected: fail, `ml` has no `segments`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/api tests/contracts tests/project -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Show a leaderboard by segment, and one entry opened`.

### Task 7: The guides, and how long it takes

**Files:**
- Modify: `docs/experiments.md` (the section "A file with a `metrics` block"), `README.md`, `docs/python.md`, `docs/cloud.md`, `docs/components.md`, `skills/ml-orient/SKILL.md`, `skills/ml-compare/SKILL.md`

- [ ] **Step 1: Write the guides,** in the plain style of the text around them, with made-up examples only. `docs/experiments.md` says: what a segment is (a name and a condition, all the rows of the partition that meet it, whatever `metrics.where` says); that every run scores them and saves them; the two answers of `ml segments` with one small example each; what a gate on a segment does and what `not scored yet` means; what happens when the file changes (scored again from the saved predictions, nothing trains, only the built-in metrics); that an image built before this change cannot run a board with segments. Remove the sentence that says segments are not scored. The other files get a few sentences each. Every statement must be true of the code: check it against the code or a test.
- [ ] **Step 2: Measure.** With a script outside the repository, make 400,000 made-up test rows with four segments, save five entries as saved forecasts on a board, change one segment, and time `ml segments` and its peak memory (`/usr/bin/time -l`). Write the two numbers, and the time of the second call, in your report. Do not commit the script or the data.
- [ ] **Step 3: Commit** with the message `Explain the scores by segment of a leaderboard`.

## Left for later

- The W&B record of a report (job type `segments`) and the two views on the page of `ml dashboard`. They are the second plan of step 3. The page reads only W&B, so it needs the record first.
- The scores by segment of a project's own metric after the file changes. They need the locked environment of a run.
- `ml sync` does not carry the reports that `ml segments` scored later. They are scored again where they are missing. The report of a run travels with its `segments` table.
- A change of the values of a column that a segment reads, in the dataset of a version, is not seen: a report is reused while the segments of the file are the same. The rows of a version are not meant to change.
- `bias` for a binary model, and an answer written as an expression, as in step 2.

## Could not verify from the code

- That an image built before this plan stops with a clear message on a plan whose board has `segments`. The library in the image restores the request, and it does not know the field.
- The numbers of the Segments table of the Claude doc. They are client data. Task 6 proves the same behaviour with made-up rows.
- How long the fold test of Task 2 and the runs of Tasks 4 to 6 take.

# The scores by segment in W&B and on the page — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each saved report of scores by segment is sent to W&B as its own record, and the page of `ml dashboard` shows the leaderboard by segment, one entry opened, and the gates on a segment in its ranking.

**Architecture:** A report is the rows of one run and one definition in the store table `segment_scores`. A record builder turns it into a small JSON record with no timestamp, and the tracker sends it as a W&B run with the job type `segments`, as it sends a finding. The page reads those records, joins each to its run, and uses the same pure functions as `ml leaderboard` and `ml segments` to check the gates and to mark the best of each column. The JavaScript only draws what Python computed.

**Tech Stack:** Python 3.11, pandas, DuckDB, pydantic, pytest, plain JavaScript and CSS in one HTML file. Tests run with warnings as errors.

**Spec:** `docs/superpowers/specs/2026-12-29-leaderboard-segments-design.md`, section "Commands and views" and step 3 of "Steps". This is the second of the two plans of that step. The first is `docs/superpowers/plans/2026-12-31-leaderboard-segments.md`: read its "Global Constraints" and its "The seam for `ml evaluate`".

**Words:** "a board" is a leaderboard file with a `metrics` block. "A report" is the scores by segment of one run under one definition. "The definition" is `segment_definition(segments)`, the digest of the names and conditions of the segments of a file. "The scores of an entry" are this mapping, which the record, `ml segments` and the page all use:

```python
{"all": PART, "segments": {"empty_shelf": PART, ...}}
PART = {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"rmse": 1.0954, "bias": -0.2}}
```

`all` is the rows that count. `actual`, `predicted` and a metric are None when they are undefined.

## Rulings of this plan

- **A report is kept apart from the runs in W&B.** Its record is saved in the config of its W&B run under the key `segments`. Every other record is under `record`. The reason is the older library. A probe built the page with the source of `claude/leaderboard-blocks-and-scoring` (`faa374b`) on a W&B project that holds reports:
  - a record shaped as a finding is, under `record`: the page stops with `KeyError: 'started_at'`;
  - the same record with a start time, under `record`: the page is built, and each report is listed as a run that is not ranked and is counted among the runs of its experiment;
  - the record under `segments`: the older library does not read it. It counts the report in `other_runs`, and its page is the one of today.
- **Only the laptop sends a report.** A SageMaker job sends its run and nothing else, as today. The report is sent when the run is imported, because that is when its scores are saved. So no image builds this record, and two versions of the library never have to agree on it.
- **A report needs no command of its own.** `ml publish RUN_ID` sends the run and every report of it. A failed sending names that command. Its answer has the receipt of the run, and the receipts of its reports under `segments` when it has some.
- **`ml sync` sends a report where it sends a run.** With a source it imports each run, then sends the run, its findings and its reports, also the ones that were never sent. Without a source it only checks what W&B has, for a report as for a run.
- **Answers of today keep their keys.** `never_sent` gets the key `segments` and a row of `ml sync` gets the key `segments` only when there is something in them.
- **Required tracking still looks at the run only.** A report that W&B has not confirmed never stops a command. It stays in `pending_publications`.
- **The page shows what W&B has.** A ranked run without a verified report of the definition of the file is `not scored yet` and fails no gate on a segment. The page never reads the result store.

## Global Constraints

- A leaderboard file without a `metrics` block, a folder without a leaderboard and a board without segments get exactly what they get today: numbers, plans, digests, messages, tables, the answers of every command, and the data of the page. The page data of such a board has no new key.
- The record of a run, the plan and the request digest do not change. Nothing in `tracking/records.py` that builds the record of a run, a finding or an experiment changes.
- With tracking off nothing is sent and no receipt is written.
- A problem with W&B never loses a report, a run or a ranking.
- `BoardSpec`, `board_rows`, `score_entry`, `board_schema`, `Project.scoring_board`, `_board_outputs`, `task_dataset`, `on_board` and `bind_board` keep their names and signatures.
- `config/project.py`, `backends/local.py` and `backends/worker.py` are not edited. `api/experiments.py` is edited in two places only, both announced to the session that coordinates: `_read_segment_scores` (Task 1) and the last `return` of `sync` (Task 3).
- Nothing under `src/machine_learning_lib/pipeline/` or `src/machine_learning_lib/artifacts/` changes.
- The repository is public. Tests and guides use small made-up rows.
- Every existing test stays green and unchanged, unless a task names it. Run tests with `ML_TEST_CACHE=<the cache dir> .venv/bin/python -W error -m pytest -q <paths>`. Never edit a file under `src/` while a test run is going. No AWS, no training outside the tests.

## Review Focus

1. **An older library builds the page from the same W&B project.** Expected: it leaves the reports out and its page is the one of today. Test in Task 2 (the record is not under `record`), and the probe of Task 6.
2. **The file changed after the reports were sent.** W&B holds reports of another definition. Expected: the page shows every ranked run as `not scored yet`, fails no gate on a segment, and stops on nothing. Test in Task 4.
3. **A report that W&B shows changed, or not finished.** Expected: it is not used, and its run is `not scored yet`. Test in Task 4.
4. **A value that is undefined, and a metric without a direction.** A segment without rows has `bias` None. Expected: the cell is never the best, a gate on it fails with `value: None`, and `bias` marks no cell. Tests in Tasks 1 and 4.
5. **W&B is off, or down.** Expected: with tracking off, no call and no receipt. With W&B down, the report is saved, one warning names `ml publish RUN_ID`, and `ml db status` lists it. Tests in Task 3.

## File Structure

- `src/machine_learning_lib/ranking/rules.py`: the pure reading of scores by segment, for the API and the page.
- `src/machine_learning_lib/results/_segments.py`, `results/_store.py`: the scores of each run of a frame, and the list of the saved reports.
- `src/machine_learning_lib/tracking/records.py`, `publication.py`, `wandb.py`: the record of a report, its receipt, its place in W&B.
- `src/machine_learning_lib/backends/publication.py`, `tracking/sync.py`, `tracking/queries.py`, `api/segments.py`, `api/experiments.py`: when a report is sent.
- `src/machine_learning_lib/dashboard/reader.py`, `boards.py`: the data of the page.
- `src/machine_learning_lib/dashboard/assets/page.js`, `page.css`: the views.
- `docs/dashboard.md`, `docs/experiments.md`, `skills/ml-dashboard/SKILL.md`: the guides.
- Tests: `tests/ranking/test_rules.py`, `tests/store/test_segment_scores.py`, `tests/tracking/test_publication.py`, `tests/tracking/test_wandb.py`, `tests/tracking/test_sync.py`, `tests/api/test_segment_reports.py`, `tests/dashboard/conftest.py`, `tests/dashboard/test_dashboard.py`.

The made-up rows are the fixtures that exist: `shop` and `blocks` of `tests/boards.py` (the configs `low` and `even` on `BOARD`, with the segment `empty_shelf: stock <= 0` and a gate on `bias` in it between -0.5 and 0.5). On the rows that count, `low` has rmse `sqrt(6/5)`, bias -0.2, wape 0.2, actual 20, predicted 16, and `even` has rmse `sqrt(8/5)`, bias 0, wape 0.2. In `empty_shelf` (one row), `low` has rmse 7, bias 3.5, wape 3.5, actual 2, predicted 9, and `even` has rmse 0, bias 0, wape 0, predicted 2. So `low` ranks first and fails both gates.

---

### Task 1: One reading of the scores by segment

A refactor, plus three small pure functions. The answers of `ml leaderboard` and `ml segments` do not change by one key.

**Files:**
- Modify: `src/machine_learning_lib/ranking/rules.py`
- Modify: `src/machine_learning_lib/results/_segments.py`
- Modify: `src/machine_learning_lib/api/experiments.py` (`_read_segment_scores` only)
- Modify: `src/machine_learning_lib/api/segments.py` (`segments`, and `_mark` moves out)
- Test: `tests/ranking/test_rules.py`, `tests/store/test_segment_scores.py`

**Interfaces:**
- Produces, in `ranking/rules.py`:
  - `failed_segment_gates(gates, values: dict) -> list[dict]`. `gates` are the gates of a board. `values` has what one entry measured, by `(segment, metric)`. For each gate with a segment that the value does not pass, one `{"metric", "segment", "value", "min", "max"}`, in the order of the gates. A value that is missing or None fails, with `value: None`.
  - `measured(scores: dict, metric: str) -> bool`: whether the scores of an entry have the metric, on the rows that count or in a segment.
  - `by_segment(scores: Sequence[dict], metric: str, segments: Iterable[str], direction: str | None, tie_within: float | None) -> list[dict]`. `scores` has the scores of each entry, best ranked first. One `{"all": CELL, "segments": {name: CELL}}` per entry, with `CELL = {"value", "rows", "best", "tied"}`, and the segments in the order given. In each column the best value by `direction` is `best`, on the first entry that has it, and the others within `tie_within` of it are `tied`, as `_mark` of `api/segments.py` does today. Without a direction nothing is marked.
  - `opened(scores: dict, metrics: Sequence[str], segments: Iterable[str]) -> dict`: the scores of one entry with the segments in the order given, and in each part the metrics in the order given, without the ones it did not measure.
- Produces, in `results/_segments.py`: `by_run(report: pd.DataFrame) -> dict[str, dict]`. `report` is a frame of `read`. For each run, its scores as "Words" defines them. A frame without rows gives `{}`.
- `_read_segment_scores(blocks, report, ranked)` keeps its signature and its answer, and calls `failed_segment_gates`. Its `report` can still be a frame with only `run_id`, `segment`, `metric` and `value`, as `tests/api/test_blocks.py` builds it, so it does not call `by_run`.
- `api.segments.segments` builds both answers with `by_run`, `measured`, `opened` and `by_segment`.

- [ ] **Step 1: Write the failing tests.** In `tests/ranking/test_rules.py`:

```python
SCORES = {
    "low": {"all": {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"rmse": 1.1, "bias": -0.2}},
            "segments": {"shelf": {"rows": 1, "actual": 2.0, "predicted": 9.0, "metrics": {"rmse": 7.0, "bias": 3.5}},
                         "none": {"rows": 0, "actual": None, "predicted": None, "metrics": {"rmse": None, "bias": None}}}},
    "even": {"all": {"rows": 5, "actual": 20.0, "predicted": 20.0, "metrics": {"rmse": 1.105, "bias": 0.0}},
             "segments": {"shelf": {"rows": 1, "actual": 2.0, "predicted": 2.0, "metrics": {"rmse": 0.0, "bias": 0.0}},
                          "none": {"rows": 0, "actual": None, "predicted": None, "metrics": {"rmse": None, "bias": None}}}},
}


def test_the_best_of_each_column_is_marked_and_the_tied_with_it():
    low, even = by_segment(list(SCORES.values()), "rmse", ["none", "shelf"], "min", 0.01)
    assert list(low["segments"]) == ["none", "shelf"]
    assert low["all"] == {"value": 1.1, "rows": 5, "best": True, "tied": False}
    assert even["all"] == {"value": 1.105, "rows": 5, "best": False, "tied": True}
    assert (low["segments"]["shelf"]["best"], even["segments"]["shelf"]["best"]) == (False, True)
    # An undefined value is never the best, and nothing is tied with nothing.
    assert low["segments"]["none"] == {"value": None, "rows": 0, "best": False, "tied": False}
    plain = by_segment(list(SCORES.values()), "bias", ["shelf"], None, 0.01)
    assert not any(cell["best"] or cell["tied"] for row in plain for cell in (row["all"], row["segments"]["shelf"]))


def test_a_gate_on_a_segment_fails_on_a_value_out_of_it_or_undefined():
    gates = Board.model_validate({**BLOCKS, "gates": [
        {"metric": "bias", "min": -0.1}, {"metric": "bias", "segment": "shelf", "max": 0.5},
        {"metric": "rmse", "segment": "none", "max": 9.0}]}).gates
    values = {("shelf", "bias"): 3.5, ("none", "rmse"): None, (None, "bias"): -9.0}
    assert failed_segment_gates(gates, values) == [
        {"metric": "bias", "segment": "shelf", "value": 3.5, "min": None, "max": 0.5},
        {"metric": "rmse", "segment": "none", "value": None, "min": None, "max": 9.0},
    ]
    assert failed_segment_gates(gates, {("shelf", "bias"): 0.5, ("none", "rmse"): 9.0}) == []
```
  `BLOCKS` is a small board dict with the segments `shelf` and `none` and the metrics `rmse` (primary) and `bias` (auxiliary). Add: `opened(SCORES["low"], ["bias", "wape", "rmse"], ["shelf"])` has only `shelf`, and its parts have the metrics in the order `bias`, `rmse`; `measured(SCORES["low"], "bias")` is true and `measured(SCORES["low"], "wape")` is false. In `tests/store/test_segment_scores.py`: `by_run` of the frame that `segment_scores` returns for the report of `segments_table()` gives `{"a": {"all": {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"rmse": 7.0}}, "segments": {"empty_shelf": {"rows": 0, "actual": None, "predicted": None, "metrics": {"rmse": None}}}}}`, and `by_run` of an empty read is `{}`.
- [ ] **Step 2: Run** `tests/ranking/test_rules.py tests/store/test_segment_scores.py -q`. Expected: the new tests fail on the imports.
- [ ] **Step 3: Implement.** Move `_mark` from `api/segments.py` to `ranking/rules.py` unchanged, and write the four functions and `by_run`. Then make `_read_segment_scores` and `segments` use them. In `segments`, the entry lists, the `not_scored` reasons and the order of every key stay what they are.
- [ ] **Step 4: Run** `tests/ranking tests/api tests/store tests/project/test_leaderboard_blocks.py tests/project/test_folder_leaderboard.py -q`. Expected: all pass, and no test file but the two of Step 1 was edited.
- [ ] **Step 5: Commit** with the message `Read the scores by segment with one set of rules`.

### Task 2: The record of a report, and its place in W&B

**Files:**
- Modify: `src/machine_learning_lib/results/_segments.py`, `src/machine_learning_lib/results/_store.py`
- Modify: `src/machine_learning_lib/tracking/records.py`, `tracking/publication.py`, `tracking/wandb.py`
- Test: `tests/store/test_segment_scores.py`, `tests/tracking/test_publication.py`, `tests/tracking/test_wandb.py`

**Interfaces:**
- Consumes: `by_run` of Task 1, `ResultStore.segment_scores`.
- Produces: `ResultStore.segment_reports(run_id: str | None = None) -> list[tuple[str, str]]`: the run and the definition of every saved report, or of those of one run, sorted. `[]` when there is no store file or no table. It writes nothing.
- Produces, in `tracking/records.py`:
  - `segments_id(store, run_id: str, definition: str) -> str`: `"segments-" + digest([store.project_name, run_id, definition])`.
  - `segments_record(store, run_id: str, definition: str) -> dict`, with exactly these keys:

```python
{"project_name": store.project_name, "template": <the config of the run>, "task": "segments",
 "run_id": segments_id(store, run_id, definition), "source_run_id": run_id,
 "definition": definition, "scores": <the scores of the run, as by_run gives them>,
 "leaderboard": <the name of the leaderboard in the plan of the run, or None>,
 "status": "completed", "log_to_leaderboard": False, "headline": None, "metrics": {},
 "selected_point": None}
```
    It raises `KeyError` naming the run when the run has no report of that definition. It holds no time.
- Produces, in `tracking/publication.py`:
  - `NOT_RUNS = (*WRITTEN, "segments")`: the kinds of record that are not a run. `_check` sends details only for a record that is not one of them.
  - `publish(store, tracker, run_id, *, finding_id=None, definition=None)` and `reconcile(...)` with the same new keyword. With `definition` they send or check the report of the run. `finding_id` together with `definition` is a `ValueError`.
  - The receipt of a report also has `source_run_id` and `definition`. `_selector` gives the `source_run_id` of a report, so the warning says `Retry with: ml publish RUN_ID`.
- Produces, in `tracking/wandb.py`: `write` saves the record of a report in the config under `segments`, and any other record under `record`, as today. `_record(remote)` reads `record`, and `segments` when there is no `record`. The summary of a report is what `_summary(record)` gives today, and no table and no artifact is sent.
- `publication_record`, `experiment_record`, `_summary` and `_published` do not change.

- [ ] **Step 1: Write the failing tests.**
  - `tests/store/test_segment_scores.py`: `segment_reports()` is `[]` on a path without a file and on a store without the table; after `save_segment_scores("a", segments_table())`, `save_segment_scores("a", segments_table(definition="other"))` and `save_segment_scores("b", segments_table())` it is `[("a", DEFINITION), ("a", "other"), ("b", DEFINITION)]`, and `segment_reports("a")` has the first two.
  - `tests/tracking/test_publication.py`, with the fixtures `store`, `persist` and `tracker` and a segments table built as `segments_table()` of `tests/store/test_segment_scores.py` is (move that helper to `tests/boards.py` so both files import it):

```python
def test_a_report_by_segment_is_sent_once_and_rebuilds_the_same(store, persist, tracker):
    persist("baseline")
    table = segments_table()
    definition = table["definition_digest"].iloc[0]
    store.save_segment_scores("baseline", table)
    record = segments_record(store, "baseline", definition)
    assert record["run_id"] == segments_id(store, "baseline", definition) != "baseline"
    assert (record["task"], record["source_run_id"], record["definition"]) == ("segments", "baseline", definition)
    assert record["scores"]["all"] == {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"rmse": 7.0}}
    assert record["scores"]["segments"]["empty_shelf"]["metrics"] == {"rmse": None}
    assert (record["leaderboard"], record["template"]) == ("units", "example.baseline")
    receipt = publish(store, tracker, "baseline", definition=definition)
    assert receipt["status"] == "confirmed"
    assert (receipt["source_run_id"], receipt["definition"]) == ("baseline", definition)
    # Saved again, the rows get a new time and the record is the same, byte for byte.
    store.save_segment_scores("baseline", table)
    assert canonical(segments_record(store, "baseline", definition)) == canonical(record)
    assert publish(store, tracker, "baseline", definition=definition)["status"] == "confirmed"
    assert tracker.writes == [("example", record["run_id"])]
    assert reconcile(store, tracker, "baseline", definition=definition)["status"] == "confirmed"
    # Other scores under the same ID are a dispute, and W&B keeps the first.
    store.save_segment_scores("baseline", segments_table(value=8.0))
    assert publish(store, tracker, "baseline", definition=definition)["status"] == "disputed"
    with pytest.raises(KeyError, match="baseline"):
        segments_record(store, "baseline", "no such definition")
    with pytest.raises(ValueError, match="not both"):
        publish(store, tracker, "baseline", finding_id="x", definition=definition)
```
    Add one more: the same run imported into a second store with `import_run` (as the tests of `tests/tracking/test_sync.py` do with `LocalSource`), with the same report saved there, gives a record with the same canonical text. Add one more: a tracker with `takes_details = True` whose `write` records its keyword arguments gets none for a report.
  - `tests/tracking/test_wandb.py`, with `provider` and the fake client of that file:

```python
def test_a_report_by_segment_is_its_own_w_and_b_run(store, persist, provider):
    tracker, client = provider
    persist("baseline")
    table = segments_table()
    definition = table["definition_digest"].iloc[0]
    store.save_segment_scores("baseline", table)
    assert publish(store, tracker, "baseline", definition=definition)["status"] == "confirmed"
    remote = client.runs_by_id[segments_id(store, "baseline", definition)]
    assert (remote.job_type, remote.group, remote.state) == ("segments", "example.baseline", "finished")
    # A library from before the reports reads only "record", so it leaves this run out.
    assert "record" not in remote.config and "started" not in remote.config
    assert json.loads(remote.config["segments"]) == segments_record(store, "baseline", definition)
    assert client.artifacts == [] and not any(key.startswith("results/") for key in remote.summary)
    assert remote.summary["source_run_id"] == "baseline" and remote.summary["leaderboard"] == "units"
    # A score that was changed in W&B is a dispute.
    changed = json.loads(remote.config["segments"])
    changed["scores"]["all"]["metrics"]["rmse"] = 0.0
    remote.config["segments"] = json.dumps(changed)
    assert reconcile(store, tracker, "baseline", definition=definition)["status"] == "disputed"
```
    Read the fixtures of the file first and adapt the names (`provider`, how the fake counts artifacts) to what it has. The assertions stay.
- [ ] **Step 2: Run** the three test files. Expected: the new tests fail on the imports.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/tracking tests/store tests/dashboard tests/api -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Describe a report by segment as its own W&B record`.

### Task 3: Send a report when it is saved

**Files:**
- Modify: `src/machine_learning_lib/backends/publication.py` (`publish_saved`)
- Modify: `src/machine_learning_lib/tracking/sync.py` (`sync_runs`), `tracking/queries.py` (`never_sent`)
- Modify: `src/machine_learning_lib/api/segments.py` (`ensure_reports`, `segments`)
- Modify: `src/machine_learning_lib/api/experiments.py` (the last `return` of `sync` only)
- Test: `tests/tracking/test_publication.py`, `tests/tracking/test_sync.py`, `tests/api/test_segment_reports.py`

**Interfaces:**
- Consumes: `publish(..., definition=)`, `reconcile(..., definition=)`, `segments_id`, `ResultStore.segment_reports` of Task 2.
- Produces: `publish_saved(project, store, tracker, run_id)`, for a run (no finding and no experiment), sends the run, then every report of it, then checks required tracking on the receipt of the run as today. Its answer is the receipt of the run, with `"segments": [receipt, ...]` added when the run has a report (changed after the review of the whole branch, so that `ml publish RUN_ID` shows what it did). So a local run, a repeated request and `ml publish RUN_ID` all send the reports, and `backends/local.py` does not change.
- Produces: `sync_runs` sends, after the run and its findings, every report of each run that is not `pending`. The row gets `"segments": [receipt, ...]` only when the run has a report.
- Produces: `never_sent(store)` gets `"segments": [{"run_id", "definition"}, ...]`, sorted, only when a saved report has no receipt.
- Produces: `ensure_reports(handle, store, name, run_ids, *, tracker=None)` sends each report right after it saves it, when `tracker` is not None. An error of the sending is logged as a warning and is never the reason of a run. `segments(name=None, *, project=None, metric=None, entry=None, tracker=None)` passes `tracker_for(handle, tracker)`.
- Produces: `api.sync` without a source (the path that only checks) adds to a row `"segments": [reconcile(..., definition=d), ...]` only when the run has a report.

- [ ] **Step 1: Write the failing tests.**
  - `tests/tracking/test_publication.py`: extend nothing that exists. Add `test_a_report_that_was_never_sent_is_named`: with one run and one saved report, `never_sent(store)["segments"] == [{"run_id": "baseline", "definition": definition}]`; after `publish(store, tracker, "baseline", definition=definition)` the key is gone and `never_sent(store)` is the `empty` of the test above it.
  - `tests/tracking/test_sync.py`: after `sync_runs(store, source, run_id="remote", tracker=tracker)`, the row has no `segments` key. Save a report of `remote` in `store`, sync again: `row["segments"]` is one receipt with the status `confirmed`, and `tracker.writes` ends with the ID of the report. A third sync writes nothing more.
  - `tests/api/test_segment_reports.py`, with `blocks` and a tracker passed in (`MemoryTracker` of `tests/tracking/conftest.py`: move the class to `tests/boards.py` if importing it is awkward):

```python
def tracked(root):
    """Turn tracking on for the project. The tests pass their own tracker."""
    with (root / "mlproject.yaml").open("a") as stream:
        stream.write("tracking: {provider: wandb, entity: team, project: shop}\n")


def test_a_run_sends_its_report_and_a_changed_file_sends_another(blocks):
    tracked(blocks)
    tracker = MemoryTracker()
    low = ml.run("low", project=blocks, tracker=tracker).run_id
    handle, store = opened(blocks)
    first = segment_definition(BOARD["segments"].items())
    sent = tracker.records["shop", segments_id(store, low, first)]
    assert sent["scores"]["segments"]["empty_shelf"]["metrics"]["bias"] == pytest.approx(3.5)
    assert sent["scores"]["all"]["rows"] == 5 and sent["source_run_id"] == low
    add_full(blocks)
    ml.segments(project=blocks, tracker=tracker)
    second = segment_definition(FULL.items())
    assert ("shop", segments_id(store, low, second)) in tracker.records
    # A second call scores nothing and sends nothing.
    writes = list(tracker.writes)
    ml.segments(project=blocks, tracker=tracker)
    assert tracker.writes == writes
    assert ml.db_status(project=blocks)["never_sent"] == {"runs": [], "findings": [], "experiments": []}
```
    Check first how `ml.run` takes a tracker (`backends/local.py`, the keyword `tracker`) and use what it has. Add three more:
    - tracking off (no `tracked`): `ml.run` and `ml.segments` after `add_full` write nothing under `<results>.tracking` and call no tracker;
    - W&B down: a tracker whose `lookup` raises `ConnectionError`. `ml.segments(project=blocks, tracker=down)` after `add_full` returns its answer with `not_scored == []`, the report is in the store, `caplog` has one line with `ml publish <the run ID>` for it, and `ml.db_status(project=blocks)["pending_publications"]` has a receipt with the `source_run_id` of the run and the new definition;
    - a store whose reports were saved with tracking off: after `tracked`, `ml.db_status` names them under `never_sent["segments"]`, `ml.publish(low, project=blocks, tracker=tracker)` sends the run and its report and returns the receipt of the run, and `ml.sync(project=blocks, run_id=low, tracker=tracker)` returns one row whose `segments` has one receipt with the status `confirmed`.
- [ ] **Step 2: Run** the three test files. Expected: the new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/tracking tests/api tests/project tests/cloud tests/dashboard -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Send a report by segment when it is saved`.

### Task 4: The page reads the reports

**Files:**
- Modify: `src/machine_learning_lib/dashboard/reader.py`, `src/machine_learning_lib/dashboard/boards.py`
- Test: `tests/dashboard/conftest.py`, `tests/dashboard/test_dashboard.py`

**Interfaces:**
- Consumes: `NOT_RUNS`, `_record` of Task 2; `failed_segment_gates`, `measured`, `by_segment`, `opened` of Task 1; `read_blocks` of `ranking/board.py`; `segment_definition` of `evaluation`.
- Produces: the reader takes a W&B run whose record is under `segments` as a run of the library, verifies it as any record, and reads no details for a record of `NOT_RUNS`.
- Produces: `arrange` leaves the records of `NOT_RUNS` out of the runs. For a board (a file with a `metrics` block) at the version of its file and with `segments`, it reads the verified reports of the definition of the file, each joined to its run by `source_run_id`:
  - every ranked run gets `"segments"`: `opened(scores, <the metrics of the file>, <the segments of the file>)`, or None when W&B has no verified report of that definition for it, or when the scores of the record lack `all` or a segment of the file;
  - every ranked run gets `"failed_segment_gates"`: what `failed_segment_gates` says of its scores, given by `(segment, metric)`, or `[]` when its `"segments"` is None;
  - `judge` is called with `barred`, true for a run that fails a gate on a segment, as `ml leaderboard` does;
  - the board gets

```python
"segments": {
    "names": [{"name": "empty_shelf", "condition": "stock <= 0"}],   # in the order of the file
    "metrics": ["rmse", "bias", "wape"],                              # primary, tie-break, auxiliary
    "gates": [{"metric": "bias", "segment": "empty_shelf", "min": -0.5, "max": 0.5}],  # only those on a segment
    "tables": {"rmse": {"direction": "min",
                        "entries": [{"id": RUN_ID, "all": CELL, "segments": {"empty_shelf": CELL}}],
                        "not_scored": [{"id": RUN_ID, "reason": "not scored yet"}]}, ...},
}
```
    One table per metric of the file. Its entries are the ranked runs that have scores with the metric (`measured`), best ranked first, with the cells of `by_segment`. The direction is the one the board knows for the metric (`ways`), else None. `not_scored` has the other ranked runs, with `"not scored yet"`, or `f"the run did not measure {metric}"` for a run with scores.
- A board of the old shape, a board without segments, a version that is not the one of the file and the runs without a leaderboard get no new key, on the board or on a run.

- [ ] **Step 1: Write the failing tests.** In `tests/dashboard/conftest.py`, add to `add` a helper as `add.finding` is: `add.segments(run_id, segments, scores)` builds a segments table for `segments` (a mapping of names to conditions) from `scores` (for `"all"` and each name: `(rows, actual, predicted, {metric: value})`), saves it with `store.save_segment_scores` and publishes it with `publish(store, tracker, run_id, definition=...)`. It returns the W&B run of the report. In `tests/dashboard/test_dashboard.py`:

```python
SHELF = {"empty_shelf": "stock <= 0"}
BLOCKS = {
    "name": "units", "version": 1, "reference": "base",
    "dataset": {"source": {"uri": "rows.parquet"}},
    "metrics": {"primary": "units_mae", "auxiliary": ["r2"]},
    "segments": SHELF,
    "gates": [{"metric": "r2", "segment": "empty_shelf", "min": 0.4}],
    "tie_within": 0.01,
}


def by_id(board):
    return {run["id"]: run for run in board["runs"]}


def test_the_page_reads_the_reports_by_segment(client, add):
    for run_id, value in (("first", 2.0), ("second", 2.01), ("third", 2.028), ("late", 3.0)):
        add(run_id, value, metrics={"test/r2": 0.6}, optimize="units_mae")
    add("check", 0.1, eligible=False, reason="opted_out")
    add.segments("first", SHELF, {"all": (5, 20.0, 16.0, {"units_mae": 2.0, "r2": 0.6}),
                                  "empty_shelf": (1, 2.0, 9.0, {"units_mae": 7.0, "r2": 0.1})})
    for run_id, value in (("second", 2.01), ("third", 2.028)):
        add.segments(run_id, SHELF, {"all": (5, 20.0, 20.0, {"units_mae": value, "r2": 0.6}),
                                     "empty_shelf": (0, None, None, {"units_mae": None, "r2": 0.5})})
    (board,) = boards(client, rules={"units": BLOCKS})
    assert ranks(board) == {"first": 1, "second": 2, "third": 3, "late": 4, "check": None}
    runs = by_id(board)
    # The first fails the gate on the segment, so the tie is measured from the second.
    assert runs["first"]["failed_segment_gates"] == [
        {"metric": "r2", "segment": "empty_shelf", "value": 0.1, "min": 0.4, "max": None}]
    assert [runs[key]["tied_for_first"] for key in ("first", "second", "third", "late")] == [False, True, True, False]
    assert runs["first"]["segments"] == {
        "all": {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"units_mae": 2.0, "r2": 0.6}},
        "segments": {"empty_shelf": {"rows": 1, "actual": 2.0, "predicted": 9.0, "metrics": {"units_mae": 7.0, "r2": 0.1}}},
    }
    assert list(runs["first"]["segments"]["all"]["metrics"]) == ["units_mae", "r2"]
    # W&B has no report of the last one. It fails no gate, and the unranked run is not read at all.
    assert runs["late"]["segments"] is None and runs["late"]["failed_segment_gates"] == []
    assert "segments" not in runs["check"] and "failed_segment_gates" not in runs["check"]
    shown = board["segments"]
    assert shown["names"] == [{"name": "empty_shelf", "condition": "stock <= 0"}]
    assert shown["metrics"] == ["units_mae", "r2"]
    assert shown["gates"] == [{"metric": "r2", "segment": "empty_shelf", "min": 0.4}]
    table = shown["tables"]["units_mae"]
    assert table["direction"] == "min" and [row["id"] for row in table["entries"]] == ["first", "second", "third"]
    assert table["entries"][0]["all"] == {"value": 2.0, "rows": 5, "best": True, "tied": False}
    assert table["entries"][1]["all"]["tied"] and not table["entries"][2]["all"]["tied"]
    assert table["entries"][0]["segments"]["empty_shelf"] == {"value": 7.0, "rows": 1, "best": True, "tied": False}
    assert table["entries"][1]["segments"]["empty_shelf"]["value"] is None
    assert table["not_scored"] == [{"id": "late", "reason": "not scored yet"}]
    assert len(board["runs"]) == 5  # The reports are not runs.
```
  Check the arithmetic against `within_tie` before trusting the tie assertions, and adjust the made-up values, not the rule, if one is off. Add these tests, in the style of the ones around them:
  - **another definition:** the same runs and reports, and `rules` whose `segments` have one more name. Every ranked run has `segments` None and `failed_segment_gates == []`, every table has no entries and four `not scored yet`, and `tied_for_first` is what it is without reports;
  - **a report that is not verified:** change `summary["record_sha256"]` of the W&B run of one report, and give another the summary `{"_runtime": 1}`. Both runs are `not scored yet`, and the page still has five runs;
  - **a record of another shape:** set `config["segments"]` of one report to a record whose `scores` is `{}`, with a matching `record_sha256` in its summary (build it with `canonical` and `digest`). Its run is `not scored yet` and nothing is raised;
  - **a metric that a run did not measure:** a report without `r2` in any part is in `tables["r2"]["not_scored"]` with `the run did not measure r2`;
  - **no new key:** `boards(client)` without rules, with `RULES` (the old shape), with `BLOCKS` minus `segments` and `gates`, and with `{**BLOCKS, "version": 2}` give boards without `segments`, whose runs have neither `segments` nor `failed_segment_gates`, also when W&B holds reports;
  - **the same answers as the commands:** with `blocks` (of `tests/boards.py`), tracking on and the fake client as `wandb` (as `test_ranks_match_the_local_leaderboard` does), run `low` and `even`, then `dashboard(project=blocks, client=client)` and read the page with `page_data`. For the one board: `{run["id"]: run["rank"]}`, `tied_for_first` and the failed gates on a segment are those of `ml.leaderboard(project=blocks)`; the cells of `board["segments"]["tables"]["rmse"]["entries"]` are those of `ml.segments(project=blocks)["entries"]` (`all` and `segments`), entry by entry; and `run["segments"]` of each ranked run is `all` and `segments` of the same entry in `ml.segments(project=blocks, entry=[...])`.
  The existing `test_the_page_reads_a_file_with_blocks_as_its_checks` must pass unchanged.
- [ ] **Step 2: Run** `tests/dashboard -q`. Expected: the new tests fail.
- [ ] **Step 3: Implement.** Keep `_board` readable: put the part for the segments in one helper of `boards.py` that takes the parsed file, the ranked rows, the reports and `ways`, and returns the block of the board and the `barred` list.
- [ ] **Step 4: Run** `tests/dashboard tests/tracking tests/api -q`. Expected: all pass.
- [ ] **Step 5: Commit** with the message `Read the reports by segment into the page`.

### Task 5: The page shows them

No test runs the JavaScript of the page. The data it draws is tested in Task 4, so this task computes nothing: no mark, no gate and no order is decided in JavaScript.

**Files:**
- Modify: `src/machine_learning_lib/dashboard/assets/page.js`, `src/machine_learning_lib/dashboard/assets/page.css`
- Test: `tests/dashboard/test_dashboard.py`

**Interfaces:**
- Consumes: `board.segments`, `run.segments` and `run.failed_segment_gates` of Task 4. All three are absent on a board without segments, and the page must then draw exactly what it draws today.

- [ ] **Step 1: Write the failing test** in `tests/dashboard/test_dashboard.py`: the page built from the runs and reports of `test_the_page_reads_the_reports_by_segment`, with `dashboard(project=..., client=client)` on a folder that has `BLOCKS` as its `leaderboard.yaml` (as `test_the_page_reads_the_leaderboard_file_of_each_folder` sets one up), contains the texts `By segment` and `Scores by segment` in its script, and its data has `boards[0]["segments"]`. (The texts are the headings below.)
- [ ] **Step 2: Run it.** Expected: fail.
- [ ] **Step 3: Implement,** in the style of the code around each part, with `h()` only, so that text from the runs reaches the page as text nodes:
  - **The ranking.** The column `Checks` is shown when the file has checks or a gate on a segment. `checked(run)` also lists each failed gate on a segment, as `<metric> in <segment> <value>`, with `undefined` for a value that is None. A ranked run whose `segments` is None, on a board with a gate on a segment, says `Not scored by segment yet` under its answer.
  - **How to read it.** `reading(board)` is also shown when the only rule is a gate on a segment. It gets one sentence for those gates, for example `In a segment, a run passes with bias in empty shelf from -0.5 to 0.5.`, and the sentence on the tie says `that passes` when there is any check or gate.
  - **By segment.** In `boardView`, after `reading(board)`: a section with the heading `By segment`, a row of choices with one button per metric of `board.segments.metrics` (the first is on at the start), and one table. A line per entry of the table of the chosen metric, with its place and its name as a link to the run. A column `All counted rows` and one per segment, each with the number of rows of the first entry under its name. A cell has the value, and `Best` or `Tied` under it, in the accent color for the best, as the ranking table marks its best. A value that is None is `–`. Under the table: the runs of `not_scored` with their reason, one sentence that says lower or higher is better or that neither side is marked, and the condition of each segment behind a `details` element.
  - **One entry opened.** In `runView`, after the table of `Scores`, when the board has segments and the run is ranked: the heading `Scores by segment` and a table with one line for `All counted rows` and one per segment, and the columns `Rows`, `Sum of the answer`, `Sum of the forecast` and one per metric of `board.segments.metrics`. When `run.segments` is None, one sentence instead: `W&B has no scores by segment of this run for the segments of the file. Run ml segments, then build the page again.` In `compareView`, after `Scores`: the same heading and the same table once per run, under the name of the run.
  - **Styles** in `page.css` only for what the existing classes (`plain-table`, `num`, `choices`, `sub`, `small`, `note`, `scroll`) do not give.
- [ ] **Step 4: Check the syntax and the tests.** Run `node --check src/machine_learning_lib/dashboard/assets/page.js` and `tests/dashboard -q`. Expected: no output from node, all tests pass.
- [ ] **Step 5: Commit** with the message `Show the scores by segment on the page`.

The look in a browser is Task 6, Step 2.

### Task 6: The guides, the probes and the look

**Files:**
- Modify: `docs/dashboard.md`, `docs/experiments.md`, `skills/ml-dashboard/SKILL.md`

- [ ] **Step 1: Write the guides,** in the plain style of the text around them, with made-up examples only. Every statement must be true of the code: check it against the code or a test.
  - `docs/dashboard.md`: the table of what is saved gets a line for the scores by segment (sent with the run, at an import, and by `ml segments`). The table of job types gets `segments`, and one sentence says that its record is under `segments` in the config and why. "What each page shows" gets the three views. Remove the paragraph that says the page does not show the scores by segment. Say what `not scored yet` means on the page and which commands fill it (`ml segments`, `ml publish RUN_ID`), and that a library from before this change leaves the reports out and counts them in `other_runs`.
  - `docs/experiments.md`, section "W&B" and "Read the scores by segment": a report is sent when it is saved, `ml publish RUN_ID` sends the reports of a run, `never_sent` can have `segments`, required tracking looks at the run only, a SageMaker job sends only its run.
  - `skills/ml-dashboard/SKILL.md`: `never_sent` can list `segments`, each with a `run_id` to give to `ml publish`. A pending receipt of a report has `source_run_id`.
- [ ] **Step 2: Look at the page.** With a script outside the repository, build a page from made-up runs and reports through the fake W&B of `tests/dashboard/conftest.py`: three ranked entries, one that fails a gate on a segment, one without a report, two segments of which one has no rows, and a second leaderboard of the old shape. Open it in a browser. Check the ranking, `By segment` with each metric, a run opened, a comparison, the dark theme, and that the leaderboard of the old shape looks as before. Fix what is wrong in Task 5's files, with its tests, and commit the fix.
- [ ] **Step 3: Probe across versions,** with the source of two commits exported with `git archive` outside the repository. Do not commit the scripts or the data.
  - Write a W&B project with this branch (runs and reports), and build the page with the source of `claude/leaderboard-blocks-and-scoring`. Expected: the page is built, the ranks are the same, no report is listed, `other_runs` is the number of reports.
  - Publish a run with the source of `2bb070d` and check it with this branch (`reconcile`), and the other way round. Expected: `confirmed` both ways, so a run sent by a job of an older image is not disputed.
  Write the results under "Checked across versions" at the end of this file.
- [ ] **Step 4: Commit** with the message `Explain the scores by segment in W&B and on the page`.

## Decided after the review of the whole branch

- **Two computers that score the same run again.** A report that arrives with its run is the same in every store. A report that `ml segments` scores later is computed where the command runs, and two computers can differ in the last digits. Both would send it under one ID. W&B keeps the first, the second computer gets a `disputed` receipt that stays, and the page is right. This is accepted. Rounding the record would make the page check a gate on other numbers than `ml leaderboard` reads. Changing the record later would dispute every report already sent, so this is best changed, if ever, before the first real report is sent.
- **`ml segments` sends only what it has just scored.** It does not look in W&B for the other reports, so it makes no call when it scores nothing. Scores saved while tracking was off are sent with `ml publish RUN_ID`. The page and the guide name both commands.
- **A task of a project cannot be named `segments`,** as it cannot be named `report` or `experiment` today. The tracker and the page take a record of that task for a report. Nothing checks the name when a task is registered.

## Left for later

- The kind of an entry (`model`, `saved forecast`, `package`) on the page. The page shows the estimator of each run, as today.
- `ml sync` from another project or from a cloud profile does not carry the reports that `ml segments` scored later in the source. They are scored again where they are missing, and sent from there.
- Reports of a definition that the file no longer has stay in W&B. Nothing reads them. `ml publish RUN_ID`, `ml sync` and `never_sent` still cover them.
- A check, when a project registers a task, that refuses the names `report`, `experiment` and `segments`.
- `ml leaderboard --source wandb` confirms the pending receipts of runs only. Those of reports are confirmed by `ml sync` or `ml publish RUN_ID`.
- When two entries have the same rank and the same value in a column, the page and `ml segments` can give `Best` to one and `Tied` to the other the other way round: the page lists equal ranks by the time they finished, the command by run ID.

## Could not verify from the code

- How long W&B takes to show a report as finished. A run takes about a minute, so the first receipt of a report is probably `pending` too.
- The size limit of a W&B config value. A report of 20 segments and 5 metrics is about 10 kB of JSON.
- How long `ml segments` takes to send after an edit of the file. It creates one W&B run per ranked entry, one after the other. With W&B out of reach it waits one timeout and logs one warning per entry.

## Checked across versions

Run on 31 December 2026 with the code of Tasks 1 to 5 (`0db29fe`), against the source of two older commits exported with `git archive`: `faa374b` (`claude/leaderboard-blocks-and-scoring`, which knows no segments) and `2bb070d` (`claude/leaderboard-segments`, the first plan). W&B was the fake client of `tests/dashboard/conftest.py`, saved to a file between the versions. The rows were made up.

| Probe | Result |
|---|---|
| A record shaped as a finding, under `record`, read by `faa374b` | The page stops with `KeyError: 'started_at'`. This is why a report is under `segments` |
| This branch writes 10 runs and 4 reports. `faa374b` builds the page | Built. The same 4 leaderboards and the same ranks. No report is listed. `other_runs` is 4 |
| The same, built by `2bb070d` | The same result |
| The page of `faa374b` opened in a browser | Every view draws, with no error |
| `2bb070d` sends a run. This branch checks it | `confirmed`. This branch then sends its report: `confirmed` |
| `faa374b` sends a run. This branch checks it | `confirmed` |
| This branch sends a run and its report. `2bb070d` and `faa374b` check the run | `confirmed` by both |

So a run that a job of an older image sent is not disputed by a newer laptop, and the other way round. No image builds the record of a report.

The probes were run again on the code after the review of the whole branch (`a717974`), with the same results.

A second probe, with the scripts of the first plan, follows a cloud run through two versions: one library plans the job as the laptop does, another runs it as the image does, and the first imports the result. It ran on the final code, with made-up rows and a tracker in memory for this branch.

| Laptop | Image | Leaderboard file | Result |
|---|---|---|---|
| This branch | `2bb070d` | With segments, `train` | The job scores the segments. The import sends the run and its report, both `confirmed`. `ml leaderboard` says `scored` and `ml segments` answers |
| This branch | `2bb070d` | With segments, `cross_validation` | The same |
| `2bb070d` | This branch | With segments, `train` | The job scores the segments. The import by `2bb070d` works, and its `ml segments` answers |
| This branch | `faa374b` | Without segments | The job runs. The import sends the run only |
| This branch | `faa374b` | With segments | The job runs and scores no segment, as that image cannot. The entry is `not scored yet`, and `ml segments` scores it from the saved predictions, as with `2bb070d` as the laptop |
| `faa374b` | This branch | Without segments | The job runs, and the import by `faa374b` works |

The scoring fingerprint of a case is the same whatever the pair of versions.

## Looked at in a browser

A page of made-up runs: one leaderboard with three segments, four ranked runs (one fails a gate on a segment, one has no report), one run that is not ranked, a segment without rows, a leaderboard whose only rules are gates on a segment with one limit each, a leaderboard with no ranked run, and a leaderboard of the old shape. Checked in the light and the dark theme: the ranking, "How to read it", "By segment" with each metric, a run opened, a comparison. No error in the console.

With the same data, the page of the old script and the page of the new script have the same HTML in every view of the leaderboard of the old shape (leaderboard, both runs, comparison, experiments, experiment, logbook), and in the views of the other leaderboard that should not change (the run that is not ranked, experiments, experiment, logbook). The charts were left out of that comparison, because they are drawn to the width of the window.

After the review of the whole branch the look was repeated: a leaderboard of 33 scored entries opens its table by segment with 20 rows and a button for the rest, a run without scores names `ml segments` and `ml publish` with its ID, and the comparison of the old and the new script still gives the same HTML.

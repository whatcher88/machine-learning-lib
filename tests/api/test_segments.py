"""The saved predictions of a run are scored again in the segments of the file of today."""

import json
import shutil
from dataclasses import asdict, replace

import pandas as pd
import pytest
from boards import BOARD, ROWS, config, write

import machine_learning_lib as ml
from machine_learning_lib.api import segments as module
from machine_learning_lib.api.segments import ensure_reports
from machine_learning_lib.config import open_project
from machine_learning_lib.data import parquet
from machine_learning_lib.evaluation import entry, segment_definition
from machine_learning_lib.results import ResultStore
from machine_learning_lib.types import BoardSpec, TaskResult

FULL = {**BOARD["segments"], "full": "stock >= 5"}
NO_PREDICTIONS = "the run saved no predictions"
TEST_ROWS = pd.Index(["t1", "t2", "t3", "t4", "t5", "t6"], name="row_id")


def add_full(root, **changes):
    write(root, "leaderboard.yaml", {**BOARD, "segments": FULL, **changes})


def opened(root):
    handle = open_project(root)
    return handle, ResultStore(handle.results_path, handle.marker.project_name)


def ran(root, *names, **kwargs):
    return [ml.run(name, project=root, **kwargs).run_id for name in names]


def scores(store, run_id, segments=FULL):
    """The report of a run by segment and metric, under the definition of the segments."""
    found = store.segment_scores([run_id], segment_definition(segments.items()))
    return {(row.segment, row.metric): row for row in found.itertuples()}


def everything_but_the_scores(store):
    with store._connection() as db:
        names = db.execute(
            "SELECT table_schema, table_name FROM information_schema.tables "
            "WHERE table_type='BASE TABLE' AND table_name <> 'segment_scores' ORDER BY ALL"
        ).fetchall()
        rows = 'SELECT t::VARCHAR FROM "{}"."{}" t ORDER BY 1'
        return {name: db.execute(rows.format(*name)).fetchall() for name in names}


def set_plan(store, run_id, change):
    with store._connection(write=True) as db:
        db.execute(
            "UPDATE runs SET plan=json_merge_patch(plan, ?) WHERE run_id=?",
            [json.dumps(change), run_id],
        )


def drop_predictions(store, run_id):
    with store._connection(write=True) as db:
        for table in ("artifacts", "task_tables"):
            db.execute(
                f"DELETE FROM {table} WHERE run_id=? AND output_key='predictions'", [run_id]
            )


def test_the_saved_predictions_are_scored_in_the_segments_of_today(blocks, monkeypatch):
    low, even = ran(blocks, "low", "even")
    handle, store = opened(blocks)
    add_full(blocks)
    before = everything_but_the_scores(store)
    reads = []
    read_rows = module.board_rows

    def counted(*args, **kwargs):
        reads.append(kwargs["columns"])
        return read_rows(*args, **kwargs)

    monkeypatch.setattr(module, "board_rows", counted)
    assert ensure_reports(handle, store, None, [low, even]) == {}
    assert reads == [("stock",)]
    for run_id, squared, predicted, shelf in ((low, 6 / 5, 16.0, 7.0), (even, 8 / 5, 20.0, 0.0)):
        found = scores(store, run_id)
        full = found["full", "rmse"]
        assert (full.rows, full.actual, full.predicted) == (5, 20.0, predicted)
        assert full.value == pytest.approx(squared**0.5)
        assert found["empty_shelf", "rmse"].value == pytest.approx(shelf)
    assert everything_but_the_scores(store) == before
    # The ranking reads them.
    assert [row["segments"] for row in ml.leaderboard(project=blocks)["entries"]] == ["scored"] * 2

    def never(*args, **kwargs):
        raise AssertionError("a run with a report was scored again")

    monkeypatch.setattr(module, "score_entry", never)
    monkeypatch.setattr(module, "board_rows", never)
    assert ensure_reports(handle, store, "units", [low, even]) == {}


def test_a_file_without_segments_needs_no_report(blocks):
    handle, store = opened(blocks)
    plain = {key: value for key, value in BOARD.items() if key != "segments"}
    write(blocks, "leaderboard.yaml", {**plain, "gates": []})
    assert ensure_reports(handle, store, None, ["train-1"]) == {}


def test_without_a_store_no_file_is_made(blocks):
    handle, store = opened(blocks)
    assert ensure_reports(handle, store, None, ["a"]) == {"a": "Unknown run 'a'"}
    assert not store.path.exists()


def test_a_run_that_cannot_be_scored_gets_its_reason(blocks):
    low, even = ran(blocks, "low", "even")
    write(blocks, "check", config("low", tasks={"train": {"score_on": "validation"}}))
    write(blocks, "other", config("even", model_name="other"))
    checked, other = ran(blocks, "check", "other")
    handle, store = opened(blocks)
    drop_predictions(store, low)
    set_plan(store, other, {"board": {"auxiliary": ["bias", "unit_errors"]}})
    add_full(blocks)
    found = ensure_reports(handle, store, None, [low, checked, "gone", other, even, even])
    assert found == {
        low: NO_PREDICTIONS,
        checked: "the run was scored on the validation rows, not on the test rows",
        "gone": "Unknown run 'gone'",
        other: "unit_errors is a metric of the project: its segments are scored in a run",
    }
    assert scores(store, even)["full", "rmse"].value == pytest.approx((8 / 5) ** 0.5)
    for run_id in (low, checked, "gone", other):
        assert scores(store, run_id) == {}


def test_a_warning_of_the_scoring_is_the_reason_of_its_run(blocks, monkeypatch):
    low, even = ran(blocks, "low", "even")
    handle, store = opened(blocks)
    add_full(blocks)
    score = entry._segments
    calls = []

    def once(*args):
        calls.append(args)
        if len(calls) == 1:
            raise ValueError("no luck")
        return score(*args)

    monkeypatch.setattr(entry, "_segments", once)
    found = ensure_reports(handle, store, None, [low, even])
    assert found == {low: "The segments of units were not scored: no luck"}
    assert scores(store, low) == {} and ("full", "rmse") in scores(store, even)


def test_an_error_of_the_scoring_is_the_reason_of_its_run(blocks):
    (low,) = ran(blocks, "low")
    handle, store = opened(blocks)
    add_full(blocks)
    more = ROWS.tail(1).assign(row_id="t7")
    pd.concat([ROWS, more]).to_parquet(blocks / "rows.parquet", index=False)
    found = ensure_reports(handle, store, None, [low])
    assert found[low].startswith("The entry has 6 rows and the leaderboard has 7")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"segments": {"full": "shelf > 0"}, "gates": []}, "segments.full: "),
        (
            {"dataset": {**BOARD["dataset"], "source": {"uri": "gone.parquet"}}},
            "File not found",
        ),
        ({"colour": "blue"}, "colour"),
    ],
)
def test_a_file_that_cannot_be_read_is_the_reason_of_every_run(blocks, change, message):
    low, even = ran(blocks, "low", "even")
    handle, store = opened(blocks)
    add_full(blocks, **change)
    found = ensure_reports(handle, store, None, [low, even])
    assert list(found) == [low, even] and all(message in reason for reason in found.values())


def test_another_name_than_that_of_the_folder_scores_nothing(blocks):
    (low,) = ran(blocks, "low")
    handle, store = opened(blocks)
    add_full(blocks)
    found = ensure_reports(handle, store, "boxes", [low])
    assert found == {low: "The leaderboard of this folder is units, not boxes"}


def test_the_folds_of_a_run_are_scored_and_averaged(blocks):
    body = config("low", tasks={"cross_validation": {"folds": 2, "splitter": "random"}})
    source = {"uri": "rows.parquet", "train": "part != 'test'", "test": "part == 'test'"}
    body["dataset"]["source"] = source
    write(blocks, "low", body)
    (low,) = ran(blocks, "low", task="cross_validation")
    handle, store = opened(blocks)
    add_full(blocks)
    assert ensure_reports(handle, store, None, [low]) == {}
    full = scores(store, low)["full", "rmse"]
    assert (full.rows, full.actual, full.predicted, full.status) == (5, 20.0, 16.0, "ok")
    assert full.value == pytest.approx((6 / 5) ** 0.5)


def saved(store, request, run_id_name, board, tables):
    """Keep a run by hand, with the board of its plan and its tables."""
    request = replace(request, project_name="shop", request_id=run_id_name)
    plan = {"board": asdict(board), "options": {"score_on": "test"}}
    run_id, _ = store.reserve(request, plan)
    store.persist(run_id, request, TaskResult(metrics={}, tables=tables), plan=plan)
    return run_id


def forecasts(column):
    return pd.DataFrame({"value": ROWS[column].tail(6).to_numpy()}, index=TEST_ROWS)


def folds(first, second):
    return pd.concat([first, second], keys=range(2), names=["fold"])


def spec(root, **changes):
    fields = {
        "name": "units", "version": 1, "uri": str(root / "rows.parquet"), "key": ("row_id",),
        "label": "units", "label_dtype": "float", "primary": "rmse", "test": "part == 'test'",
        "where": "stock > 0",
    }
    return BoardSpec(**{**fields, **changes})


def test_the_report_of_two_folds_is_their_mean(blocks, example_request):
    handle, store = opened(blocks)
    add_full(blocks)
    table = folds(forecasts("low"), forecasts("even"))
    run_id = saved(store, example_request, "folds", spec(blocks), {"predictions": table})
    assert ensure_reports(handle, store, None, [run_id]) == {}
    full = scores(store, run_id)["full", "rmse"]
    assert (full.actual, full.predicted) == (20.0, 18.0)
    assert full.value == pytest.approx(((6 / 5) ** 0.5 + (8 / 5) ** 0.5) / 2)


RECALL = "recall_at_1pct_fpr"
SOLD = [True, False, True, True, True, False]
CHANCES = [0.9, 0.8, 0.6, 0.3, 0.1, 0.2]


def sold_board(root):
    """A leaderboard of a true or false answer, ranked by a metric with a threshold."""
    rows = ROWS.assign(sold=[False] * 5 + SOLD)
    rows.to_parquet(root / "sold.parquet", index=False)
    dataset = {**BOARD["dataset"], "label": {"definition": "sold", "dtype": "bool"}}
    dataset["source"] = {"uri": "sold.parquet", "test": "part == 'test'"}
    write(
        root,
        "leaderboard.yaml",
        {**BOARD, "dataset": dataset, "metrics": {"primary": RECALL}, "segments": FULL,
         "gates": []},
    )
    return spec(
        root, uri=str(root / "sold.parquet"), label="sold", label_dtype="bool", primary=RECALL,
        where=None,
    )


def test_a_metric_with_a_threshold_takes_the_one_of_the_run(blocks, example_request):
    handle, store = opened(blocks)
    board = sold_board(blocks)
    predictions = pd.DataFrame({"probability": CHANCES}, index=TEST_ROWS)
    point = pd.DataFrame([{"metric": RECALL, "threshold": 0.5}])
    tables = {"predictions": predictions, "operating_points": point}
    one = saved(store, example_request, "one", board, tables)
    none = saved(store, example_request, "none", board, {"predictions": predictions})
    two = folds(predictions, predictions)
    many = saved(store, example_request, "many", board, {"predictions": two})
    found = ensure_reports(handle, store, None, [many, none, one])
    assert found == {
        many: "a run with folds and a threshold metric is scored by segment in a run",
        none: f"No table 'operating_points' in run {none!r}",
    }
    # On a full shelf 0.9 and 0.6 of the three sales reach 0.5.
    assert scores(store, one)["full", RECALL].value == pytest.approx(2 / 3)


def test_the_rows_of_an_s3_address_come_through_the_cache(blocks, monkeypatch):
    (low,) = ran(blocks, "low")
    handle, store = opened(blocks)
    uri = "s3://example/board/rows.parquet"
    source = {**BOARD["dataset"]["source"], "uri": uri}
    add_full(blocks, dataset={**BOARD["dataset"], "source": source})
    copy = blocks / "copy.parquet"
    shutil.copy(blocks / "rows.parquet", copy)
    (blocks / "rows.parquet").unlink()
    asked = []

    def fetch(address):
        asked.append(address)
        return copy

    monkeypatch.setattr(parquet, "cached_file", fetch)
    assert ensure_reports(handle, store, None, [low]) == {}
    assert asked == [uri] and ("full", "rmse") in scores(store, low)


def test_a_run_of_another_leaderboard_or_of_none_is_not_scored(blocks, example_request):
    handle, store = opened(blocks)
    add_full(blocks)
    tables = {"predictions": forecasts("low")}
    boxes = saved(store, example_request, "boxes", spec(blocks, name="boxes"), tables)
    plain = saved(store, example_request, "plain", spec(blocks), tables)
    set_plan(store, plain, {"board": None})
    assert ensure_reports(handle, store, None, [boxes, plain]) == {
        boxes: "the run is of the leaderboard boxes, not units",
        plain: "the run has no leaderboard with a metrics block in its plan",
    }

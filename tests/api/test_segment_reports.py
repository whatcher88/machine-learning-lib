"""The saved predictions of a run are scored again in the segments of the file of today."""

import importlib
import json
import shutil
from dataclasses import asdict, replace

import pandas as pd
import pytest
from boards import BOARD, ROWS, MemoryTracker, config, write

import machine_learning_lib as ml
from machine_learning_lib import cli
from machine_learning_lib.api.segments import ensure_reports
from machine_learning_lib.backends import publication
from machine_learning_lib.config import open_project
from machine_learning_lib.data import parquet
from machine_learning_lib.evaluation import entry, segment_definition
from machine_learning_lib.results import ResultStore
from machine_learning_lib.tracking.records import segments_id
from machine_learning_lib.types import BoardSpec, TaskResult

FULL = {**BOARD["segments"], "full": "stock >= 5"}
NO_PREDICTIONS = "the run saved no predictions"
CHANGED = "the rows of the leaderboard changed since the run: "
TEST_ROWS = pd.Index(["t1", "t2", "t3", "t4", "t5", "t6"], name="row_id")
# The module, not the function of the same name that the package exports.
module = importlib.import_module("machine_learning_lib.api.segments")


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


def test_rows_that_changed_under_the_same_keys_are_not_scored(blocks):
    low, even = ran(blocks, "low", "even")
    handle, store = opened(blocks)
    add_full(blocks)
    ROWS.assign(units=ROWS["units"] + 10).to_parquet(blocks / "rows.parquet", index=False)
    # A second call says the same, because the first one saved nothing.
    for _ in range(2):
        found = ensure_reports(handle, store, None, [low, even])
        assert list(found) == [low, even]
        assert all(reason.startswith(f"{CHANGED}rmse is ") for reason in found.values())
        assert "on them and the run has 1.095" in found[low]
        assert scores(store, low) == scores(store, even) == {}


def test_a_metric_is_undefined_on_both_sides_or_on_neither(blocks, example_request):
    handle, store = opened(blocks)
    add_full(blocks)
    # The two rows without a sale count, so the answer adds up to zero and there is no bias.
    board = spec(blocks, where="units == 0", auxiliary=("bias",))
    tables = {"predictions": forecasts("low")}
    both = saved(store, example_request, "both", board, tables, rmse=0.0)
    one = saved(store, example_request, "one", board, tables, rmse=0.0, bias=1.0)
    assert ensure_reports(handle, store, None, [both, one]) == {
        one: f"{CHANGED}bias is undefined on them and the run has 1.0"
    }
    assert ("full", "rmse") in scores(store, both) and scores(store, one) == {}


def test_a_run_of_another_version_is_not_scored_and_nothing_is_read(blocks, monkeypatch):
    low, even = ran(blocks, "low", "even")
    handle, store = opened(blocks)
    add_full(blocks, version=2)

    def never(*args, **kwargs):
        raise AssertionError("read")

    monkeypatch.setattr(module, "_rows_file", never)
    monkeypatch.setattr(module, "board_rows", never)
    reason = "the run is of units version 1 and the file is units version 2"
    assert ensure_reports(handle, store, None, [low, even]) == {low: reason, even: reason}


def test_an_unexpected_error_names_its_type_and_is_logged(blocks, monkeypatch, caplog):
    low, even = ran(blocks, "low", "even")
    write(blocks, "third", config("even", model_name="third"))
    (third,) = ran(blocks, "third")
    handle, store = opened(blocks)
    set_plan(store, third, {"options": {"score_on": None}})
    add_full(blocks)
    read = module.saved_predictions
    calls = []

    def once(*args):
        calls.append(args)
        if len(calls) == 1:
            raise AttributeError("boom")
        return read(*args)

    monkeypatch.setattr(module, "saved_predictions", once)
    assert ensure_reports(handle, store, None, [low, even, third]) == {
        low: "AttributeError: boom",
        third: "KeyError: 'score_on'",
    }
    assert ("full", "rmse") in scores(store, even)
    logged = {record.exc_info[0] for record in caplog.records if record.exc_info}
    assert logged == {AttributeError, KeyError}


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


def saved(store, request, run_id_name, board, tables, **metrics):
    """Keep a run by hand, with the board of its plan, its tables and its test metrics."""
    request = replace(request, project_name="shop", request_id=run_id_name)
    plan = {"board": asdict(board), "options": {"score_on": "test"}}
    run_id, _ = store.reserve(request, plan)
    metrics = {f"test/{name}": value for name, value in metrics.items()}
    store.persist(run_id, request, TaskResult(metrics=metrics, tables=tables), plan=plan)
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
    tables = {"predictions": table}
    mean = ((6 / 5) ** 0.5 + (8 / 5) ** 0.5) / 2
    other = saved(store, example_request, "other", spec(blocks), tables, rmse=(6 / 5) ** 0.5)
    assert ensure_reports(handle, store, None, [other])[other].startswith(f"{CHANGED}rmse is ")
    assert scores(store, other) == {}
    run_id = saved(store, example_request, "folds", spec(blocks), tables, rmse=mean)
    assert ensure_reports(handle, store, None, [run_id]) == {}
    full = scores(store, run_id)["full", "rmse"]
    assert (full.actual, full.predicted) == (20.0, 18.0)
    assert full.value == pytest.approx(((6 / 5) ** 0.5 + (8 / 5) ** 0.5) / 2)


def test_a_metric_that_one_fold_does_not_define_is_partial(blocks, example_request):
    handle, store = opened(blocks)
    # Only t5 has an empty shelf, and it was sold.
    kinds = [1, 0, 1, 1, 1, 0]
    ROWS.assign(kind=[0] * 5 + kinds).to_parquet(blocks / "kinds.parquet", index=False)
    dataset = {**BOARD["dataset"], "label": {"definition": "kind", "dtype": "int"}}
    dataset["source"] = {"uri": "kinds.parquet", "test": "part == 'test'"}
    metrics = {"where": "stock > 0", "primary": "macro_f1"}
    add_full(blocks, dataset=dataset, metrics=metrics, gates=[])
    board = spec(
        blocks, uri=str(blocks / "kinds.parquet"), label="kind", label_dtype="int",
        primary="macro_f1",
    )

    def chances(answers):
        sold = pd.Series(answers, index=TEST_ROWS, dtype=float)
        return pd.DataFrame({"probability.0": 1 - sold, "probability.1": sold})

    # Both folds are right on the rows that count. The second one says that t5 was not sold.
    # For the first one no row of the segment is of class 0, so its score is not defined.
    tables = {"predictions": folds(chances(kinds), chances([1, 0, 1, 1, 0, 0]))}
    run_id = saved(store, example_request, "folds", board, tables, macro_f1=1.0)
    assert ensure_reports(handle, store, None, [run_id]) == {}
    found = scores(store, run_id)
    shelf, full = found["empty_shelf", "macro_f1"], found["full", "macro_f1"]
    assert (shelf.status, shelf.value, shelf.rows) == ("partial", 0.0, 1)
    assert shelf.reason == "class absent from targets and predictions"
    assert (full.status, full.value) == ("ok", 1.0)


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
    # On all the test rows 0.9 and 0.6 of the four sales reach 0.5.
    one = saved(store, example_request, "one", board, tables, **{RECALL: 0.5})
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
        boxes: "the run is of boxes version 1 and the file is units version 1",
        plain: "the run has no leaderboard with a metrics block in its plan",
    }


@pytest.fixture
def full(blocks):
    """The runs of low and even, made before the file got the segment full."""
    low, even = ran(blocks, "low", "even")
    add_full(blocks)
    return blocks, low, even


def near(value):
    return pytest.approx(value)


def cell(value, rows, mark=None):
    return {"value": value, "rows": rows, "best": mark == "best", "tied": mark == "tied"}


def head(rank, run_id, name):
    return {"rank": rank, "run_id": run_id, "name": name, "kind": "saved forecast"}


def marks(answer):
    """The mark of every column of every entry: best, tied or nothing."""
    found = {}
    for row in answer["entries"]:
        for column, got in {"all": row["all"], **row["segments"]}.items():
            assert not (got["best"] and got["tied"])
            mark = "best" if got["best"] else "tied" if got["tied"] else None
            found[row["name"], column] = mark
    return found


def test_the_leaderboard_by_segment(full):
    root, low, even = full
    answer = ml.segments(project=root)
    squared_low, squared_even = near((6 / 5) ** 0.5), near((8 / 5) ** 0.5)
    assert answer == {
        "leaderboard": "units",
        "version": 1,
        "metric": "rmse",
        "direction": "min",
        "definition": segment_definition(FULL.items()),
        "segments": FULL,
        "entries": [
            {
                **head(1, low, "low"),
                "all": cell(squared_low, 5, "best"),
                "segments": {
                    "empty_shelf": cell(near(7.0), 1),
                    "full": cell(squared_low, 5, "best"),
                },
            },
            {
                **head(2, even, "even"),
                "all": cell(squared_even, 5),
                "segments": {
                    "empty_shelf": cell(near(0.0), 1, "best"),
                    "full": cell(squared_even, 5),
                },
            },
        ],
        "not_scored": [],
    }
    assert [row["segments"] for row in ml.leaderboard(project=root)["entries"]] == ["scored"] * 2


def test_of_two_equal_values_the_first_ranked_is_best_and_the_other_tied(full):
    root, *_ = full
    answer = ml.segments("units", project=root, metric="wape")
    assert answer["metric"] == "wape" and answer["direction"] == "min"
    assert marks(answer) == {
        ("low", "all"): "best",
        ("even", "all"): "tied",
        ("low", "full"): "best",
        ("even", "full"): "tied",
        ("low", "empty_shelf"): None,
        ("even", "empty_shelf"): "best",
    }


def test_a_value_within_tie_within_of_the_best_is_tied(full):
    root, *_ = full
    add_full(root, tie_within=0.2)
    assert marks(ml.segments(project=root)) == {
        ("low", "all"): "best",
        ("even", "all"): "tied",  # 1.265 is within a fifth of 1.095.
        ("low", "full"): "best",
        ("even", "full"): "tied",
        ("low", "empty_shelf"): None,
        ("even", "empty_shelf"): "best",
    }


def test_a_metric_without_a_direction_has_no_mark(full):
    root, *_ = full
    answer = ml.segments(project=root, metric="bias")
    assert answer["direction"] is None
    assert set(marks(answer).values()) == {None}
    assert answer["entries"][0]["all"]["value"] == near(-0.2)


def test_the_higher_value_is_best_and_an_undefined_one_is_not_marked(blocks):
    add_full(blocks, metrics={**BOARD["metrics"], "auxiliary": ["bias", "wape", "r2"]})
    ran(blocks, "low", "even")
    answer = ml.segments(project=blocks, metric="r2")
    assert answer["direction"] == "max"
    low, even = answer["entries"]
    assert low["all"]["value"] > even["all"]["value"]
    assert (low["all"]["best"], even["all"]["best"]) == (True, False)
    # r2 of one row is not defined.
    for row in (low, even):
        assert row["segments"]["empty_shelf"] == cell(None, 1)


def test_an_entry_opened_has_every_metric_in_every_segment(full):
    root, low, even = full
    answer = ml.segments(project=root, entry=["even", low])

    def part(rows, actual, predicted, rmse, bias, wape):
        metrics = {"rmse": near(rmse), "bias": near(bias), "wape": near(wape)}
        return {"rows": rows, "actual": actual, "predicted": predicted, "metrics": metrics}

    counted_even = part(5, 20.0, 20.0, (8 / 5) ** 0.5, 0.0, 0.2)
    counted_low = part(5, 20.0, 16.0, (6 / 5) ** 0.5, -0.2, 0.2)
    assert answer == {
        "leaderboard": "units",
        "version": 1,
        "definition": segment_definition(FULL.items()),
        "metrics": ["rmse", "bias", "wape"],
        "segments": FULL,
        "entries": [
            {
                **head(2, even, "even"),
                "all": counted_even,
                "segments": {
                    "empty_shelf": part(1, 2.0, 2.0, 0.0, 0.0, 0.0),
                    "full": counted_even,
                },
            },
            {
                **head(1, low, "low"),
                "all": counted_low,
                "segments": {
                    "empty_shelf": part(1, 2.0, 9.0, 7.0, 3.5, 3.5),
                    "full": counted_low,
                },
            },
        ],
        "not_scored": [],
    }


def test_a_name_is_the_best_ranked_entry_of_its_config(blocks):
    (first,) = ran(blocks, "low")
    write(blocks, "low", config("low", trainer={"seed": 2}))
    (second,) = ran(blocks, "low")
    add_full(blocks)
    ranked = [row["run_id"] for row in ml.leaderboard(project=blocks)["entries"]]
    assert sorted(ranked) == sorted([first, second])
    answer = ml.segments(project=blocks, entry=["low"])
    assert [row["run_id"] for row in answer["entries"]] == ranked[:1]
    answer = ml.segments(project=blocks, entry=ranked[1])
    assert [row["run_id"] for row in answer["entries"]] == ranked[1:]


def test_an_entry_that_cannot_be_scored_is_listed_and_the_others_are_shown(full):
    root, low, even = full
    drop_predictions(opened(root)[1], low)
    missing = [{"run_id": low, "name": "low", "reason": NO_PREDICTIONS}]
    answer = ml.segments(project=root)
    assert answer["not_scored"] == missing
    assert [row["run_id"] for row in answer["entries"]] == [even]
    assert set(marks(answer).values()) == {"best"}
    answer = ml.segments(project=root, entry=["low", "even"])
    assert answer["not_scored"] == missing
    assert [row["run_id"] for row in answer["entries"]] == [even]
    # An entry that was not asked for is not listed.
    assert ml.segments(project=root, entry=["even"])["not_scored"] == []


SQUARED = """
from machine_learning_lib import register

@register.metric("squared_miss", input="value", direction="min")
def squared_miss(actual, predicted):
    return float(((predicted - actual) ** 2).sum())
"""


def add_metric_of_the_project(root):
    """Give the shop a package with one metric."""
    folder = root / "src/shop_scores_ml/metrics"
    folder.mkdir(parents=True)
    (folder.parent / "__init__.py").write_text("")
    (folder / "__init__.py").write_text(SQUARED)
    (root / "pyproject.toml").write_text(
        '[build-system]\nrequires=["hatchling>=1.27"]\nbuild-backend="hatchling.build"\n'
        '[project]\nname="shop_scores_ml"\nversion="1.0.0"\n'
        'dependencies=["machine-learning-lib"]\n'
    )
    with (root / "mlproject.yaml").open("a") as stream:
        stream.write("components: {package: shop_scores_ml}\n")


def test_an_auxiliary_metric_of_the_project_is_marked(blocks):
    add_metric_of_the_project(blocks)
    auxiliary = ["bias", "wape", "squared_miss"]
    add_full(blocks, metrics={**BOARD["metrics"], "auxiliary": auxiliary})
    ran(blocks, "low", "even")
    answer = ml.segments(project=blocks, metric="squared_miss")
    assert answer["direction"] == "min" and answer["not_scored"] == []
    assert [row["all"]["value"] for row in answer["entries"]] == [near(6.0), near(8.0)]
    assert marks(answer) == {
        ("low", "all"): "best",
        ("even", "all"): None,
        ("low", "full"): "best",
        ("even", "full"): None,
        ("low", "empty_shelf"): None,
        ("even", "empty_shelf"): "best",
    }


def test_the_direction_is_the_one_of_a_ranked_run_that_has_the_metric(full):
    root, low, even = full
    store = opened(root)[1]
    set_plan(store, low, {"metric_definitions": {"wape": None}})
    assert ml.segments(project=root, metric="wape")["direction"] == "min"
    set_plan(store, even, {"metric_definitions": {"wape": None}})
    assert ml.segments(project=root, metric="wape")["direction"] is None


def test_a_metric_added_after_the_runs_was_not_measured(full):
    root, low, even = full
    add_full(root, metrics={**BOARD["metrics"], "auxiliary": ["bias", "wape", "mae"]})
    reason = "the run did not measure mae"
    answer = ml.segments(project=root, metric="mae")
    assert answer["entries"] == [] and answer["direction"] is None
    assert answer["not_scored"] == [
        {"run_id": low, "name": "low", "reason": reason},
        {"run_id": even, "name": "even", "reason": reason},
    ]
    answer = ml.segments(project=root, entry=["low", "even"])
    assert answer["metrics"] == ["rmse", "bias", "wape", "mae"] and answer["not_scored"] == []
    for row in answer["entries"]:
        for part in (row["all"], *row["segments"].values()):
            assert set(part["metrics"]) == {"rmse", "bias", "wape"}


def test_a_segment_without_rows_has_no_value_and_no_mark(blocks):
    add_full(blocks, segments={**FULL, "none": "stock > 100"})
    ran(blocks, "low", "even")
    for row in ml.segments(project=blocks)["entries"]:
        assert row["segments"]["none"] == cell(None, 0)
    for row in ml.segments(project=blocks, entry=["low", "even"])["entries"]:
        part = row["segments"]["none"]
        assert part["rows"] == 0
        assert part["metrics"] == {"rmse": None, "bias": None, "wape": None}


def test_an_entry_named_twice_is_opened_once(full):
    root, low, even = full
    answer = ml.segments(project=root, entry=["even", "low", "even", low])
    assert [row["run_id"] for row in answer["entries"]] == [even, low]


def refused(root, **kwargs):
    with pytest.raises(ValueError) as caught:
        ml.segments(project=root, **kwargs)
    return str(caught.value)


def test_the_old_shape_of_file_has_no_segments(shop):
    write(shop, "leaderboard.yaml", {"name": "units", "version": 1, "reference": "even"})
    assert refused(shop) == "Segments are set in a leaderboard file with a metrics block"


def test_a_file_without_segments_is_refused(blocks):
    plain = {key: value for key, value in BOARD.items() if key != "segments"}
    write(blocks, "leaderboard.yaml", {**plain, "gates": []})
    assert refused(blocks) == "The leaderboard units has no segments. Add segments to its file"


def test_a_metric_or_an_entry_that_is_not_there_is_refused_with_those_that_are(full):
    root, *_ = full
    assert refused(root, metric="mae") == (
        "The leaderboard units does not list the metric 'mae'. It lists: rmse, bias, wape"
    )
    assert refused(root, entry=["low", "boxes"]) == (
        "No ranked entry is named 'boxes'. The ranked entries are: low, even"
    )
    assert refused(root, metric="rmse", entry=["low"]) == (
        "Leave out metric or entry: an opened entry has every metric"
    )


@pytest.mark.parametrize("kwargs", [{}, {"metric": "bias"}, {"entry": ["low"]}])
def test_a_leaderboard_that_nothing_ran_on_says_what_to_do(blocks, kwargs):
    reason = "No run of units version {} yet. Run a config to get one"
    assert refused(blocks, **kwargs) == reason.format(1)
    handle, store = opened(blocks)
    assert not store.path.exists()
    # ml leaderboard keeps the errors that it had.
    with pytest.raises(FileNotFoundError):
        ml.leaderboard(project=blocks)
    ran(blocks, "low")
    add_full(blocks, version=2)
    assert refused(blocks, **kwargs) == reason.format(2)
    with pytest.raises(KeyError, match="Unknown leaderboard 'units' version 2"):
        ml.leaderboard(project=blocks)


def test_the_command_prints_the_same_answer_as_json(full, capsys):
    root, *_ = full
    # A segment without rows has undefined values, which must be printed as null.
    add_full(root, segments={**FULL, "none": "stock > 100"})
    for options, kwargs in (
        ([], {}),
        (["units", "--metric", "wape"], {"name": "units", "metric": "wape"}),
        (["--entry", "low", "--entry", "even"], {"entry": ["low", "even"]}),
    ):
        assert cli.main(["segments", "--project", str(root), *options]) == 0
        printed = capsys.readouterr().out
        assert "NaN" not in printed and "null" in printed
        assert json.loads(printed) == ml.segments(project=root, **kwargs)
    assert cli.main(["segments", "--project", str(root), "--metric", "mae"]) == 2
    assert "It lists: rmse, bias, wape" in capsys.readouterr().err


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
    never = ml.db_status(project=blocks)["never_sent"]
    assert never == {"runs": [], "findings": [], "experiments": []}


def test_with_tracking_off_nothing_is_sent(blocks, monkeypatch):
    def never(**kwargs):
        raise AssertionError("a tracker was made")

    monkeypatch.setattr(publication, "WandbTracker", never)
    ran(blocks, "low")
    add_full(blocks)
    assert ml.segments(project=blocks)["not_scored"] == []
    store = opened(blocks)[1]
    assert not store.path.with_name(store.path.name + ".tracking").exists()


def test_a_report_is_saved_when_wandb_is_down(blocks, caplog):
    class Down(MemoryTracker):
        def lookup(self, project_name, run_id):
            raise ConnectionError("private details")

    tracked(blocks)
    (low,) = ran(blocks, "low", tracker=MemoryTracker())
    add_full(blocks)
    caplog.clear()
    assert ml.segments(project=blocks, tracker=Down())["not_scored"] == []
    assert ("full", "rmse") in scores(opened(blocks)[1], low)
    (line,) = caplog.messages
    assert f"ml publish {low}" in line
    (pending,) = ml.db_status(project=blocks)["pending_publications"]
    assert pending["source_run_id"] == low
    assert pending["definition"] == segment_definition(FULL.items())


def test_an_error_of_the_sending_is_not_the_reason_of_a_run(blocks, monkeypatch, caplog):
    (low,) = ran(blocks, "low")
    handle, store = opened(blocks)
    add_full(blocks)

    def broken(*args, **kwargs):
        raise OSError("private details")

    monkeypatch.setattr(module, "publish", broken)
    assert ensure_reports(handle, store, None, [low], tracker=MemoryTracker()) == {}
    assert ("full", "rmse") in scores(store, low)
    assert f"ml publish {low}" in caplog.text and "private details" not in caplog.text


def test_reports_saved_with_tracking_off_are_named_and_sent(blocks):
    (low,) = ran(blocks, "low")
    tracked(blocks)
    handle, store = opened(blocks)
    definition = segment_definition(BOARD["segments"].items())
    never = ml.db_status(project=blocks)["never_sent"]
    assert never["segments"] == [{"run_id": low, "definition": definition}]
    tracker = MemoryTracker()
    receipt = ml.publish(low, project=blocks, tracker=tracker)
    assert (receipt["run_id"], receipt["status"]) == (low, "confirmed")
    assert ("shop", segments_id(store, low, definition)) in tracker.records
    (report,) = receipt["segments"]
    assert (report["status"], report["source_run_id"]) == ("confirmed", low)
    assert "segments" not in ml.db_status(project=blocks)["never_sent"]
    (row,) = ml.sync(project=blocks, run_id=low, tracker=tracker)
    assert [r["status"] for r in row["segments"]] == ["confirmed"]

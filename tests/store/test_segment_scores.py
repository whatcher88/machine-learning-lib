"""The scores by segment of a run are kept beside it, to read those of many runs at once."""

from dataclasses import replace

import pandas as pd
import pytest
from boards import BOARD, OLD, config, scored, write

import machine_learning_lib as ml
from machine_learning_lib.config import open_project
from machine_learning_lib.evaluation import entry, segment_definition
from machine_learning_lib.results import ResultStore
from machine_learning_lib.results._database import _MIGRATIONS
from machine_learning_lib.results._segments import by_run
from machine_learning_lib.tracking.local_source import LocalSource
from machine_learning_lib.types import TaskResult

COLUMNS = [
    "run_id", "definition", "segment", "rows", "actual", "predicted", "metric", "value",
    "status", "reason", "created_at",
]
PAIRS = [["empty_shelf", "stock <= 0"]]
DEFINITION = segment_definition(PAIRS)
PLAN = {"board": {"segments": PAIRS}}


@pytest.fixture
def store(tmp_path):
    return ResultStore(tmp_path / ".ml/results.duckdb", "example")


def segments_table(definition=DEFINITION, value=7.0):
    """The rows that count and one segment whose metric is undefined."""
    whole = {"dimension": "all", "label": "all", "rows": 5, "actual": 20.0, "predicted": 16.0}
    shelf = {"dimension": "segment", "label": "empty_shelf", "rows": 0}
    shelf |= {"actual": float("nan"), "predicted": None}
    return pd.DataFrame(
        [
            {**whole, "metric": "rmse", "value": value, "status": "ok", "reason": None},
            {**shelf, "metric": "rmse", "value": None, "status": "undefined", "reason": "no rows"},
        ]
    ).assign(definition_digest=definition, split="test", point_id="train")


def has_table(store):
    with store._connection() as db:
        names = db.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
        ).fetchall()
    return ("segment_scores",) in names


def read(store, run_id, definition=DEFINITION):
    """The report of a run by segment and metric."""
    found = store.segment_scores([run_id], definition)
    return {(row["segment"], row["metric"]): row for row in found.to_dict("records")}


def test_a_read_of_no_report_creates_nothing(store, example_request, example_result):
    found = store.segment_scores(["a"], "d")
    assert found.empty and list(found) == COLUMNS
    assert not store.path.exists()
    store.persist("a", example_request, example_result)
    found = store.segment_scores(["a"], "d")
    assert found.empty and list(found) == COLUMNS
    assert not has_table(store)


def test_a_report_is_read_back_and_a_second_save_replaces_it(store):
    store.save_segment_scores("a", segments_table())
    rows = read(store, "a")
    assert set(rows) == {(None, "rmse"), ("empty_shelf", "rmse")}
    whole, shelf = rows[None, "rmse"], rows["empty_shelf", "rmse"]
    assert (whole["run_id"], whole["definition"]) == ("a", DEFINITION)
    assert (whole["rows"], whole["actual"], whole["predicted"], whole["value"]) == (5, 20, 16, 7)
    assert whole["status"] == "ok" and whole["reason"] is None and whole["created_at"]
    assert shelf["value"] is None and shelf["actual"] is None and shelf["predicted"] is None
    assert (shelf["rows"], shelf["status"], shelf["reason"]) == (0, "undefined", "no rows")

    store.save_segment_scores("b", segments_table(value=1.0))
    store.save_segment_scores("a", segments_table("other", value=2.0))
    store.save_segment_scores("a", segments_table(value=3.0))
    assert len(store.segment_scores(["a"], DEFINITION)) == 2
    assert read(store, "a")[None, "rmse"]["value"] == 3.0
    assert read(store, "a", "other")[None, "rmse"]["value"] == 2.0
    both = store.segment_scores(["b", "a", "absent"], DEFINITION)
    assert sorted(both["run_id"]) == ["a", "a", "b", "b"]
    assert store.segment_scores([], DEFINITION).empty


def test_the_reports_that_are_read_are_given_by_run(store):
    store.save_segment_scores("a", segments_table())
    whole = {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"rmse": 7.0}}
    shelf = {"rows": 0, "actual": None, "predicted": None, "metrics": {"rmse": None}}
    assert by_run(store.segment_scores(["a"], DEFINITION)) == {
        "a": {"all": whole, "segments": {"empty_shelf": shelf}}
    }
    assert by_run(store.segment_scores(["absent"], DEFINITION)) == {}


@pytest.mark.parametrize(
    "table",
    [
        segments_table().assign(point_id=["point_0", "point_1"]),
        segments_table().assign(split=["validation", "test"]),
        segments_table().assign(definition_digest=["one", "two"]),
        pd.concat([segments_table(), segments_table()], ignore_index=True),
        segments_table().drop(columns="actual"),
    ],
    ids=["points", "splits", "definitions", "repeated", "columns"],
)
def test_a_table_that_is_not_one_report_is_refused(store, table):
    with pytest.raises(ValueError, match="segments table"):
        store.save_segment_scores("a", table)
    assert not store.path.is_file() or not has_table(store)


@pytest.mark.parametrize(
    "table",
    [segments_table("other"), segments_table().assign(point_id=["point_0", "point_1"])],
    ids=["another definition", "points"],
)
def test_a_report_that_cannot_be_saved_does_not_cost_the_run(
    store, example_request, example_result, caplog, table
):
    result = replace(example_result, tables={"segments": table})
    saved = store.persist("a", example_request, result, plan=PLAN)
    assert saved.status == "completed" and len(saved.table("segments")) == 2
    assert not has_table(store)
    assert "The scores by segment of run a were not saved: " in caplog.text


def test_a_run_without_segments_saves_no_report(store, example_request, caplog):
    result = TaskResult(metrics={}, tables={"segments": segments_table()})
    store.persist("a", example_request, result, plan={"board": {}})
    store.persist("b", replace(example_request, request_id="b"), result)
    assert not has_table(store) and not caplog.records


@pytest.mark.parametrize("names", [["model"], ["units", "Units"], [""]])
def test_a_refused_result_table_keeps_the_message_it_had(store, example_request, names):
    result = TaskResult(metrics={}, tables={name: segments_table() for name in names})
    with pytest.raises(ValueError) as refused:
        store.persist("a", example_request, result)
    assert str(refused.value) == "Expected unique named result tables distinct from model"


@pytest.mark.parametrize("name", ["segment_scores", "Segment_Scores"])
def test_no_run_table_can_take_the_name_of_the_reports(store, example_request, name):
    result = TaskResult(metrics={}, tables={name: segments_table()})
    with pytest.raises(ValueError) as refused:
        store.persist("a", example_request, result)
    assert str(refused.value) == (
        "A result table cannot be named segment_scores: "
        "the store keeps the scores by segment under that name"
    )


def test_an_older_table_of_that_name_is_left_alone(blocks, caplog):  # noqa: F811
    store = ResultStore(blocks / ".ml/results.duckdb", "shop")
    # An older library let a task name a table of its own segment_scores.
    with store._connection(write=True) as db:
        db.execute("CREATE VIEW Segment_Scores AS SELECT 'old' AS run_id")
    run = ml.run("low", project=blocks)
    assert run.status == "completed" and len(run.table("segments")) == 6
    message = f"The scores by segment of run {run.run_id} were not saved: "
    assert message in caplog.text
    assert store.segment_scores([run.run_id, "old"], DEFINITION).empty
    with pytest.raises(ValueError, match="segment_scores"):
        store.save_segment_scores(run.run_id, segments_table())


def check_scores(store, run_id):
    """The scores that low has on the rows that count and on its one empty shelf."""
    rows = read(store, run_id)
    assert {segment for segment, _ in rows} == {None, "empty_shelf"} and len(rows) == 6
    whole = {name: rows[None, name]["value"] for name in ("rmse", "bias")}
    assert whole == {"rmse": pytest.approx((6 / 5) ** 0.5), "bias": pytest.approx(-0.2)}
    shelf = {name: rows["empty_shelf", name]["value"] for name in ("rmse", "bias", "wape")}
    assert shelf == {"rmse": 7.0, "bias": 3.5, "wape": 3.5}
    for segment, sums in ((None, (5, 20.0, 16.0)), ("empty_shelf", (1, 2.0, 9.0))):
        row = rows[segment, "rmse"]
        assert (row["rows"], row["actual"], row["predicted"]) == sums


def test_a_board_run_saves_its_report_when_saved_and_when_brought_in(
    blocks, tmp_path  # noqa: F811
):
    run = ml.run("low", project=blocks)
    source = ResultStore(blocks / ".ml/results.duckdb", "shop")
    check_scores(source, run.run_id)

    request = open_project(blocks).plan("low", request_id=run.request_id).request
    stored = source.get_run(run.run_id)
    result = TaskResult(
        metrics=dict(stored.metrics),
        tables={key: stored.table(key) for key in source.table_descriptors(run.run_id)},
        diagnostics=dict(stored.diagnostics),
        selected_point=stored.selected_point,
        headline=stored.headline,
    )
    target = ResultStore(tmp_path / "other.duckdb", "shop")
    arguments = (run.run_id, request, result)
    options = {
        "plan": source.get_plan(run.run_id),
        "manifest": source.get_manifest(run.run_id),
        "archive": source.read_archive(run.run_id),
    }
    target.import_run(*arguments, **options)
    check_scores(target, run.run_id)
    # A second import of the same run adds no row.
    target.import_run(*arguments, **options)
    check_scores(target, run.run_id)

    with target._connection() as db:
        assert db.execute("SELECT version FROM store_info").fetchone() == (len(_MIGRATIONS),)
    assert len(_MIGRATIONS) == 3
    assert "segment_scores" in ml.db_schema(project=blocks)


def test_a_run_of_a_library_without_segments_is_brought_in_and_scored_later(
    blocks, tmp_path  # noqa: F811
):
    plan, result, evidence = scored(blocks, "low")
    plan["agent"] = "local"
    project = open_project(blocks)
    request = project.restore_request(plan)
    # An older image reads the same plan into a request without segments, and saves no table.
    older = replace(request, board=replace(request.board, segments=()))
    tables = {name: table for name, table in result.tables.items() if name != "segments"}
    image = ResultStore(tmp_path / "image.duckdb", "shop")
    run_id, _ = image.reserve(older, plan)
    options = {"archive": b"model", "plan": plan}
    image.persist(
        run_id, older, replace(result, tables=tables), scoring_fingerprints=evidence, **options
    )

    store = ResultStore(project.results_path, "shop")
    sent = LocalSource(image).fetch(run_id).result
    store.import_run(run_id, request, sent, manifest=image.get_manifest(run_id), **options)
    (row,) = ml.leaderboard(project=blocks)["entries"]
    assert (row["run_id"], row["rank"], row["segments"]) == (run_id, 1, "not scored yet")
    assert read(store, run_id) == {}
    answer = ml.segments(project=blocks)
    assert [row["run_id"] for row in answer["entries"]] == [run_id]
    assert answer["not_scored"] == []
    check_scores(store, run_id)


def with_folds(root):
    body = config("low", tasks={"cross_validation": {"folds": 2, "splitter": "random"}})
    source = {"uri": "rows.parquet", "train": "part != 'test'", "test": "part == 'test'"}
    body["dataset"]["source"] = source
    write(root, "low", body)


def test_a_run_with_folds_saves_the_mean_of_its_folds(blocks):  # noqa: F811
    with_folds(blocks)
    run = ml.run("low", task="cross_validation", project=blocks)
    check_scores(ResultStore(blocks / ".ml/results.duckdb", "shop"), run.run_id)


@pytest.mark.parametrize("failed", [[0], [1], [0, 1]])
def test_the_segments_are_kept_only_when_every_fold_has_them(
    blocks, monkeypatch, failed  # noqa: F811
):
    with_folds(blocks)
    score = entry._segments
    calls = []

    def fails(*args):
        calls.append(args)
        if len(calls) - 1 in failed:
            raise ValueError("no luck")
        return score(*args)

    with monkeypatch.context() as patch, pytest.warns(UserWarning) as caught:
        patch.setattr(entry, "_segments", fails)
        plan, result, evidence = scored(blocks, "low", task="cross_validation")
    assert len(calls) == 2
    # Each fold says why, and the task says once what it means for the run.
    assert [str(warning.message) for warning in caught] == [
        *["The segments of units were not scored: no luck"] * len(failed),
        f"The segments of units were not kept: {len(failed)} of 2 folds had none",
    ]
    assert result.metrics["test/rmse"] == pytest.approx((6 / 5) ** 0.5)
    assert {"folds", "predictions"} <= set(result.tables)
    assert not {"segments", "fold_segments"} & set(result.tables)

    project = open_project(blocks)
    request = project.restore_request(plan)
    plan["agent"] = "local"
    store = ResultStore(project.results_path, "shop")
    run_id, _ = store.reserve(request, plan)
    store.persist(run_id, request, result, plan=plan, scoring_fingerprints=evidence)
    assert read(store, run_id) == {}
    # So the run waits to be scored, and its saved predictions give the whole report.
    assert ml.leaderboard(project=blocks)["entries"][0]["segments"] == "not scored yet"
    assert ml.segments(project=blocks)["not_scored"] == []
    check_scores(store, run_id)


def test_a_run_of_the_old_shape_saves_no_report(shop, caplog):  # noqa: F811
    evaluation = {**OLD["evaluation"], "segments": {"segment": {"empty_shelf": "stock <= 0"}}}
    body = config("low", **{**OLD, "evaluation": evaluation})
    body["dataset"]["context"] = ["stock"]
    write(shop, "low", body)
    run = ml.run("low", project=shop)
    assert set(run.table("segments")["dimension"]) == {"all", "segment"}
    store = ResultStore(shop / ".ml/results.duckdb", "shop")
    assert not has_table(store) and not caplog.records


def test_a_board_without_segments_saves_no_report(shop):  # noqa: F811
    board = {key: value for key, value in BOARD.items() if key != "segments"}
    write(shop, "leaderboard.yaml", {**board, "gates": BOARD["gates"][:1]})
    for name in ("low", "even"):
        write(shop, name, config(name))
    ml.run("low", project=shop)
    assert not has_table(ResultStore(shop / ".ml/results.duckdb", "shop"))

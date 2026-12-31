"""A leaderboard file with blocks says how every config of its folder is measured."""

import json
import os
import re
from dataclasses import replace
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

import machine_learning_lib as ml
from machine_learning_lib.backends import local
from machine_learning_lib.backends.execution import execute_task
from machine_learning_lib.backends.planning import bind_board, task_dataset
from machine_learning_lib.config import ConfigError, open_project
from machine_learning_lib.ranking import Reference
from machine_learning_lib.results import ResultStore
from machine_learning_lib.results._store import _request
from machine_learning_lib.tasks import LocalTaskContext
from machine_learning_lib.types import BoardSpec, Predictions, PredictionSchema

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

def test_a_check_on_a_metric_that_a_file_of_the_old_shape_lacks_is_refused(shop):
    board = {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"}
    write(shop, "leaderboard.yaml", {**board, "checks": {"r2": {"max": 1.0}}})
    write(shop, "low", config("low", **OLD))
    message = "The checks name metrics that this leaderboard lacks: ['r2']"
    with pytest.raises(ValueError, match=re.escape(message)):
        scored(shop, "low")

def test_an_unknown_key_in_a_file_of_the_old_shape_is_refused(shop):
    board = {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"}
    write(shop, "leaderboard.yaml", {**board, "colour": "blue"})
    write(shop, "low", config("low", **OLD))
    with pytest.raises(ValidationError, match=r"colour\n\s+Extra inputs are not permitted"):
        scored(shop, "low")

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
        where="stock > 0", auxiliary=("bias", "wape"), segments=(("empty_shelf", "stock <= 0"),),
    )
    assert resolution.sources["evaluation.metrics.1.name"].name == "leaderboard.yaml"
    assert request.options.outputs["predictions"] is True
    assert request.options.outputs["training_history"] == "selected"

def test_a_config_takes_its_tie_breaks_from_the_leaderboard(blocks):
    metrics = {"primary": "rmse", "tie_break": ["wape", "mae"], "auxiliary": ["bias"]}
    write(blocks, "leaderboard.yaml", {**BOARD, "metrics": metrics})
    request = open_project(blocks).plan("low").request
    assert (request.trainer.optimize, request.trainer.tie_break) == ("rmse", ("wape", "mae"))
    assert [metric.name for metric in request.evaluation] == ["rmse", "wape", "mae", "bias"]
    plan, _, _ = scored(blocks, "even")
    assert plan["ranking_reference"]["decisions"] == [["rmse", "min"], ["wape", "min"], ["mae", "min"]]

@pytest.mark.parametrize("strategy", [{"optimize": "bias"}, {"optimize": "rmse", "tie_break": ["bias"]}])
def test_a_metric_that_is_only_shown_decides_nothing(shop, strategy):
    metrics = [{"name": "rmse"}, {"name": "bias"}]
    body = config("low", trainer={"seed": 1, "strategy": strategy}, evaluation={"metrics": metrics})
    write(shop, "low", body)
    with pytest.raises(ConfigError, match=r"low\.yaml: trainer\.strategy = 'bias': This score is only shown"):
        open_project(shop).plan("low")

def test_a_config_cannot_weigh_the_rows_of_the_leaderboard(blocks):
    body = config("low")
    body["dataset"]["scoring_weight_column"] = "stock"
    write(blocks, "low", body)
    message = "dataset.scoring_weight_column = 'stock': The leaderboard units sets the metrics"
    with pytest.raises(ConfigError, match=re.escape(message)):
        open_project(blocks).plan("low")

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
        ({"metrics": {"primary": "rmse", "tie_break": ["bias"]}, "gates": []}, "metrics.tie_break.*no better side"),
        ({"metrics": {"primary": "rmse", "auxiliary": ["unit_forecast"]}, "gates": []}, "metrics.auxiliary.*unit_forecast"),
        ({"metrics": {"primary": "rmse", "auxiliary": ["biass"]}, "gates": []}, "metrics.auxiliary.*biass"),
        ({"metrics": {**BOARD["metrics"], "where": "shelf > 0"}}, "metrics.where.*shelf"),
        ({"segments": {"empty_shelf": "stock <= 'none'"}}, "segments.empty_shelf"),
        ({"dataset": {"source": {"uri": "rows.parquet"}}}, "dataset.key"),
        ({"dataset": {**BOARD["dataset"], "source": {"uri": "gone.parquet"}}}, r"dataset\.source\.uri = 'gone\.parquet': File not found"),
        ({"dataset": {**BOARD["dataset"], "key": ["row_id", "day"]}}, r"dataset\.key = \['day'\]: The rows lack"),
        ({"dataset": {**BOARD["dataset"], "label": {"definition": "sold", "dtype": "int"}}}, r"dataset\.label\.definition = 'sold': Expected one column"),
    ],
)
def test_the_file_is_checked_against_its_dataset_and_the_registry(blocks, change, message):
    write(blocks, "leaderboard.yaml", {**BOARD, **change})
    with pytest.raises(ConfigError, match=message):
        open_project(blocks).plan("low")

@pytest.mark.parametrize("block", ["gates", "segments"])
def test_a_file_with_new_blocks_but_no_metrics_is_refused_when_a_config_is_planned(blocks, block):
    old = {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"}
    write(blocks, "leaderboard.yaml", {**old, block: BOARD[block]})
    write(blocks, "low", config("low", **OLD))
    with pytest.raises(ConfigError, match=rf"leaderboard\.yaml.*{block}.*metrics"):
        open_project(blocks).plan("low")

def test_a_board_on_prepared_rows_takes_its_dataset_from_them(blocks):
    rows = ROWS.rename(columns={"part": "partition", "units": "label"})
    rows.to_parquet(blocks / "prepared.parquet", index=False)
    write(blocks, "leaderboard.yaml", {**BOARD, "dataset": {"source": {"uri": "prepared.parquet"}}})
    board = open_project(blocks).scoring_board("regression")
    assert (board.key, board.label, board.label_dtype) == (("row_id",), "label", "float")
    assert (board.test, board.validation) == ("partition == 'test'", "partition == 'validation'")

def test_a_shared_leaderboard_measures_the_configs_that_name_it(blocks):
    (blocks / "leaderboard.yaml").unlink()
    (blocks / "leaderboards").mkdir()
    source = {**BOARD["dataset"]["source"], "uri": "s3://example/board/rows.parquet"}
    shared = {**BOARD, "dataset": {**BOARD["dataset"], "source": source}}
    write(blocks, "leaderboards/units.yaml", shared)
    write(blocks, "low", config("low", leaderboard={"name": "units", "enabled": False}))
    project = open_project(blocks)
    assert project.board_uri("low") == "s3://example/board/rows.parquet"
    local = str(blocks / "rows.parquet")
    request = project.plan("low", files={source["uri"]: local}).request
    assert (request.board.name, request.board.uri) == ("units", local)

def test_a_shared_leaderboard_has_the_name_of_its_file(blocks):
    (blocks / "leaderboard.yaml").unlink()
    (blocks / "leaderboards").mkdir()
    path = blocks / "leaderboards/sales.yaml"
    write(blocks, "leaderboards/sales.yaml", BOARD)
    message = f"{path}: name = 'units': Leaderboard name differs from its filename"
    for enabled in (True, False):
        write(blocks, "low", config("low", leaderboard={"name": "sales", "enabled": enabled}))
        with pytest.raises(ConfigError, match=re.escape(message)):
            open_project(blocks).plan("low")
    # The one of a model folder has any name.
    write(blocks, "leaderboard.yaml", BOARD)
    write(blocks, "low", config("low"))
    assert open_project(blocks).plan("low").request.board.name == "units"

@pytest.mark.parametrize(
    ("outputs", "history"),
    [
        ({}, "selected"),
        ({"training_history": False}, "selected"),
        ({"training_history": "selected"}, "selected"),
        ({"training_history": "all"}, "all"),
    ],
)
def test_a_run_of_a_leaderboard_always_saves_its_history(blocks, outputs, history):
    write(blocks, "low", config("low", tasks={"train": {"outputs": outputs}}))
    project = open_project(blocks)
    assert project.plan("low").request.options.outputs["training_history"] == history
    # An evaluation fits nothing.
    assert project.plan("low", task="evaluate").request.options.outputs == {"predictions": True}
    assert project.board_uri("low") is None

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

@pytest.mark.parametrize("split", ["test", "validation"])
def test_a_leaderboard_that_counts_no_scored_row_is_refused_before_any_fit(blocks, split):
    # Rows of the other partition meet the condition.
    where = "stock > 4" if split == "validation" else "stock == 1"
    write(blocks, "leaderboard.yaml", {**BOARD, "metrics": {**BOARD["metrics"], "where": where}})
    write(blocks, "low", config("low", tasks={"train": {"score_on": split}}))
    project = open_project(blocks)
    message = f"The leaderboard units counts none of its {split} rows: metrics.where = {where!r}"
    with pytest.raises(ValueError, match=re.escape(message)):
        task_dataset(project, project.plan("low").request)

@pytest.mark.parametrize(
    ("block", "metrics"),
    [
        ("metrics.primary = 'rmse'", {"primary": "rmse"}),
        ("metrics.tie_break = 'mae'", {"primary": "brier_score", "tie_break": ["mae"]}),
        ("metrics.auxiliary = 'bias'", {"primary": "brier_score", "auxiliary": ["bias"]}),
    ],
)
@pytest.mark.parametrize("prepared", [False, True])
def test_a_metric_of_numbers_cannot_measure_a_true_or_false_answer(blocks, block, metrics, prepared):
    rows = ROWS.assign(sold=ROWS["units"] > 0)
    dataset = {**BOARD["dataset"], "label": {"definition": "sold", "dtype": "bool"}}
    if prepared:  # The file says nothing of the answer. The rows do.
        rows = ROWS.rename(columns={"part": "partition"}).assign(label=ROWS["units"] > 0)
        dataset = {"source": {"uri": "rows.parquet"}}
    rows.to_parquet(blocks / "rows.parquet", index=False)
    write(blocks, "leaderboard.yaml", {**BOARD, "dataset": dataset, "metrics": metrics, "gates": []})
    with pytest.raises(ConfigError) as caught:
        open_project(blocks).scoring_board("binary")
    message = "This metric compares numbers, so dataset.label.dtype must be int or float, not bool"
    assert str(caught.value) == f"{blocks / 'leaderboard.yaml'}: {block}: {message}"

def test_folds_get_the_metrics_on_their_own_rows(blocks):
    body = config("low", tasks={"cross_validation": {"folds": 2, "splitter": "random"}})
    body["dataset"]["source"] = {"uri": "rows.parquet", "train": "part != 'test'", "test": "part == 'test'"}
    write(blocks, "low", body)
    _, result, _ = scored(blocks, "low", task="cross_validation")
    assert {k: result.metrics[k] for k in RANKED} == RANKED and "validation/rmse" in result.metrics
    assert result.tables["folds"]["test_rows"].tolist() == [6, 6]
    assert result.diagnostics["folds"][0]["counts"] == {"rows": 6, "counted_rows": 5}

def test_an_experiment_task_scores_its_chosen_point_on_the_leaderboard(blocks):
    curve = {"cv": "cross_validation", "fractions": [0.5, 1.0], "report_at": 1.0}
    folds = {"folds": 2, "splitter": "random"}
    body = config("low", tasks={"cross_validation": folds, "learning_curves": curve})
    body["dataset"]["source"] = {"uri": "rows.parquet", "train": "part != 'test'", "test": "part == 'test'"}
    write(blocks, "low", body)
    plan, result, evidence = scored(blocks, "low", task="learning_curves")
    assert {k: result.metrics[k] for k in RANKED} == RANKED
    assert result.selected_point == "point_1"
    assert plan["log_to_leaderboard"] is True and set(evidence) == {prints(plan)[1]}

def test_a_changed_where_needs_a_new_version_and_a_changed_gate_does_not(blocks):
    def reserve(name):
        project = open_project(blocks)
        resolution = project.plan("low", request_id=name)
        plan = resolution.execution_plan(task_dataset(project, resolution.request))
        bind_board(project, resolution, plan, None, None)
        store = ResultStore(project.results_path, project.marker.project_name)
        return store.reserve(resolution.request, {**plan, "agent": "local"})[1]

    assert reserve("first")
    write(blocks, "leaderboard.yaml", {**BOARD, "gates": [{"metric": "wape", "max": 0.3}]})
    assert reserve("another-gate")
    changed = {**BOARD, "metrics": {**BOARD["metrics"], "where": "stock > 1"}}
    write(blocks, "leaderboard.yaml", changed)
    with pytest.raises(ValueError, match="Frozen reference changed. Use a new leaderboard version"):
        reserve("another-where")
    write(blocks, "leaderboard.yaml", {**changed, "version": 2})
    assert reserve("another-version")

def test_an_older_version_is_read_by_its_own_checks(shop):
    old = {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"}
    write(shop, "leaderboard.yaml", {**old, "checks": {"mae": {"max": 1.0}}})
    write(shop, "low", config("low", **OLD))
    plan, result, evidence = scored(shop, "low")
    project = open_project(shop)
    store = ResultStore(project.results_path, project.marker.project_name)
    request = project.restore_request(plan)
    plan["agent"] = "local"
    run_id, _ = store.reserve(request, plan)
    store.persist(
        run_id, request, result, archive=b"model", plan=plan, scoring_fingerprints=evidence
    )
    write(shop, "leaderboard.yaml", {**BOARD, "version": 2})
    found = ml.leaderboard(project=shop, version=1)
    assert found["rules"] == {"checks": {"mae": {"max": 1.0}}} and "metrics" not in found
    (row,) = found["entries"]
    assert row["failed_checks"] == ["mae"] and "failed_gates" not in row
    assert not {"name", "kind", "segments"} & set(row)

def test_a_run_on_the_validation_rows_is_not_reserved(blocks):
    # even is the reference of the leaderboard. Today freeze refuses its plan when it is not scored on test.
    write(blocks, "even", config("even", tasks={"train": {"score_on": "validation"}}))
    plan, result, evidence = scored(blocks, "even")
    assert set(result.metrics) == {"validation/rmse", "validation/bias", "validation/wape"}
    assert plan["log_to_leaderboard"] is False and "ranking_reference" not in plan
    assert plan["leaderboard"] == {"name": "units", "enabled": True, "version": 1}
    assert result.headline is None and evidence == ()

def test_asking_to_rank_a_run_on_the_validation_rows_is_refused(blocks):
    def bound(override=None, **train):
        write(blocks, "low", config("low", tasks={"train": {"score_on": "validation", **train}}))
        project = open_project(blocks)
        resolution = project.plan("low")
        plan = resolution.execution_plan(task_dataset(project, resolution.request))
        bind_board(project, resolution, plan, None, override)
        return plan["log_to_leaderboard"]

    reason = "A run scored on validation is never ranked in the leaderboard units"
    message = f"--leaderboard (log_to_leaderboard=True): {reason}"
    with pytest.raises(ValueError, match=re.escape(message)):
        bound(True)
    message = f"{blocks / 'configs/low.yaml'}: tasks.train.log_to_leaderboard = True: {reason}"
    with pytest.raises(ConfigError, match=re.escape(message)):
        bound(log_to_leaderboard=True)
    # The caller decides over the config, and the default asks for nothing.
    assert bound(False, log_to_leaderboard=True) is False
    assert bound(log_to_leaderboard=False) is bound() is False

def test_a_plan_without_a_board_is_the_plan_of_before(shop):
    board = {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"}
    write(shop, "leaderboard.yaml", {**board, "checks": {"mae": {"max": 1.0}}})
    write(shop, "low", config("low", **OLD))
    plan, _, _ = scored(shop, "low")
    assert "board" not in plan
    assert plan["fingerprints"]["run"] == "2206cbb46fa0e99660aa9066f71aa5b1833a196c05a996a9bcdde2ca34e67a63"
    project = open_project(shop)
    # The store digests the request too, and a saved plan is read back without the key.
    request = project.restore_request(plan)
    assert request.board is None and "board" not in _request(request, None)[0]

def test_a_board_without_segments_keeps_its_plan(blocks):
    board = {key: value for key, value in BOARD.items() if key != "segments"}
    write(blocks, "leaderboard.yaml", {**board, "gates": BOARD["gates"][:1]})
    plan, _, _ = scored(blocks, "low")
    assert plan["fingerprints"] == {
        "recipe": "ef301e13e0a699e5c44c4232c69db55cea59877f0ab93cb5aa749c50217f332c",
        "evaluation": "2621da84ffe27f6e46c1b857bb31bc8046b928469a0949f2a6e731792527ea4f",
        "membership": "4837c6237152e347621f39ccc4e388acc411112ad6ed5785c610e7e83bb2d367",
        "run": "05cbec70a6dd26cded12e85ed85e028ea4726f25e0bf902f24f2dfb8a5e52b9e",
        "scoring": "68531e31f901006435cc01fb9706c3d0d6150a80746abebc8226483cbca3e7be",
    }
    # The store digests the request with its plan. Both hold the folder of this test, so it goes.
    plan["dataset"]["uri"] = plan["board"]["uri"] = "rows.parquet"
    request = open_project(blocks).restore_request(plan)
    assert _request(request, plan)[1] == "90c70d4a8392ae88f711e92ea1c94d4aff6e07f681e4f0fd4c294e10fce79951"

def test_a_run_scores_a_segment_that_reads_a_narrow_key(blocks):
    ROWS.assign(row_id=pd.Series(range(1, 12), dtype="int32")).to_parquet(blocks / "rows.parquet", index=False)
    # The test rows are 6 to 11. low forecasts 8 and 9 for the units 10 and 2 of the rows 9 and 10.
    segments = {"empty_shelf": "stock <= 0", "late": "row_id in (9, 10)"}
    write(blocks, "leaderboard.yaml", {**BOARD, "segments": segments})
    _, result, _ = scored(blocks, "low")
    table = result.tables["segments"].query("metric == 'rmse'").set_index("label")
    assert table["rows"].to_dict() == {"all": 5, "empty_shelf": 1, "late": 2}
    assert table.loc["late", "value"] == pytest.approx(26.5**0.5)

def test_the_segments_of_a_plan_come_back_in_the_request(blocks):
    project = open_project(blocks)
    resolution = project.plan("low")
    data = task_dataset(project, resolution.request)
    # A name such as token is no credential: the plan keeps it.
    segments = (("empty_shelf", "stock <= 0"), ("token", "stock > 1"))
    plans = []
    for found in ((), segments):
        board = replace(resolution.request.board, segments=found)
        changed = replace(resolution, request=replace(resolution.request, board=board))
        plans.append(changed.execution_plan(data))
        assert project.restore_request(plans[-1]).board == board
    without, scored_by_segment = plans
    assert "segments" not in without["board"]
    assert scored_by_segment["board"]["segments"] == [list(pair) for pair in segments]
    # The segments decide no ranking.
    assert prints(without) == prints(scored_by_segment)

def test_the_answer_and_the_types_of_the_leaderboard_reach_the_scoring(blocks):
    # sold is stored as 0 and 1. The leaderboard reads it as bool and the config as int.
    rows = ROWS.assign(sold=[1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0])
    rows.to_parquet(blocks / "rows.parquet", index=False)
    dataset = {**BOARD["dataset"], "label": {"definition": "sold", "dtype": "bool"}}
    metrics = {"where": "sold == 1", "primary": "brier_score"}
    write(blocks, "leaderboard.yaml", {**BOARD, "dataset": dataset, "metrics": metrics, "gates": []})
    for name in ("low", "even"):
        body = config(name, problem="binary", pipeline={"estimator": {"name": "logistic_regression"}})
        body["dataset"]["label"] = {"definition": "sold", "dtype": "int"}
        write(blocks, name, body)
    project = open_project(blocks)
    batch = task_dataset(project, project.plan("low").request).test
    assert batch.y.dtype == bool and batch.sample_weight is None
    assert list(batch.context) == ["sold", "stock"] and batch.context.attrs["types"]["sold"] == "BIGINT"
    _, result, evidence = scored(blocks, "low")
    assert result.diagnostics["counts"] == {"rows": 6, "counted_rows": 4} and len(evidence) == 1
    chance = result.tables["predictions"]["probability"][["t1", "t3", "t4", "t5"]]
    assert result.metrics == {"test/brier_score": pytest.approx(((1 - chance) ** 2).mean())}

def test_a_config_with_another_key_than_the_leaderboard_is_refused(blocks):
    ROWS.rename(columns={"row_id": "id"}).to_parquet(blocks / "low.parquet", index=False)
    body = config("low")
    body["dataset"].update(key=["id"], source={**SOURCE, "uri": "low.parquet"})
    write(blocks, "low", body)
    with pytest.raises(ValueError, match=r"6 are not on it.*key is \['id'\].*\['row_id'\]"):
        scored(blocks, "low")

@pytest.mark.parametrize("key", [["row_id"], ["shelf", "row_id"]])
def test_keys_of_another_type_than_those_of_the_leaderboard_are_named(blocks, key):
    rows = ROWS.assign(shelf=1, row_id=[str(n) for n in range(11)])
    rows.to_parquet(blocks / "rows.parquet", index=False)
    rows.assign(row_id=range(11)).to_parquet(blocks / "low.parquet", index=False)
    write(blocks, "leaderboard.yaml", {**BOARD, "dataset": {**BOARD["dataset"], "key": key}})
    body = config("low")
    body["dataset"].update(key=key, source={**SOURCE, "uri": "low.parquet"})
    write(blocks, "low", body)
    message = (
        "low has 6 test rows and the leaderboard units has 6: 6 rows of the leaderboard are missing "
        "and 6 are not on it. The key row_id has whole numbers in the config and text in the "
        "leaderboard, so store it with one type. Check dataset.filters"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        scored(blocks, "low")
    # Whole and decimal numbers match, so their type is not the reason of a difference.
    rows.assign(row_id=range(11)).to_parquet(blocks / "rows.parquet", index=False)
    moved = rows.assign(row_id=[n + 0.0 for n in range(10)] + [99.0])
    moved.to_parquet(blocks / "low.parquet", index=False)
    with pytest.raises(ValueError, match="1 rows of .* 1 are not on it. Check dataset.filters"):
        scored(blocks, "low")

def test_keys_of_two_types_that_match_are_not_blamed_for_a_missing_row(blocks):
    days = pd.date_range("2026-01-01", periods=11)
    ROWS.assign(row_id=days.date).to_parquet(blocks / "rows.parquet", index=False)
    ROWS.assign(row_id=days).to_parquet(blocks / "low.parquet", index=False)
    body = config("low")
    body["dataset"]["source"] = {**SOURCE, "uri": "low.parquet"}
    write(blocks, "low", body)
    # Every midnight is a date of the leaderboard.
    plan, _, _ = scored(blocks, "low")
    assert len(plan["scored_keys"]) == 6
    ROWS.assign(row_id=days)[:-1].to_parquet(blocks / "low.parquet", index=False)
    message = (
        "low has 5 test rows and the leaderboard units has 6: 1 rows of the leaderboard are missing "
        "and 0 are not on it. Check dataset.filters, trainer.filters.eval and the test rows of the "
        "config"
    )
    with pytest.raises(ValueError) as caught:
        scored(blocks, "low")
    assert str(caught.value) == message

def test_a_run_and_its_replay_read_the_rows_of_the_leaderboard_from_s3(blocks, monkeypatch):
    uri = "s3://example/board/rows.parquet"
    source = {**BOARD["dataset"]["source"], "uri": uri}
    write(blocks, "leaderboard.yaml", {**BOARD, "dataset": {**BOARD["dataset"], "source": source}})
    copies = [blocks / "first.parquet", blocks / "second.parquet"]

    def fetch(address, *, cache_dir):
        assert address == uri
        copies[0].write_bytes((blocks / "rows.parquet").read_bytes())
        return copies[0]

    monkeypatch.setattr(local, "cached_file", fetch)
    run = ml.run("low", project=blocks)
    plan = ml.inspect_run(run.run_id, project=blocks)["plan"]
    assert (plan["board_uri"], plan["board"]["uri"]) == (uri, str(copies[0]))
    assert run.metrics == RANKED
    # The copy of the training may be gone. The replay gets its own.
    copies.pop(0).unlink()
    again = ml.run("low", project=blocks, task="evaluate", source_run_id=run.run_id)
    plan = ml.inspect_run(again.run_id, project=blocks)["plan"]
    assert (plan["board_uri"], plan["board"]["uri"]) == (uri, str(copies[0]))
    assert again.metrics == run.metrics
    ranked = [row for row in ml.leaderboard("units", project=blocks)["entries"] if row["rank"]]
    assert [row["run_id"] for row in ranked] == [run.run_id]

SEGMENTS = {"segments": {"size": {"big": "low > 4", "small": "low <= 4"}}}

def test_a_segments_file_for_a_run_of_the_leaderboard_is_refused(blocks):
    write(blocks, "review.yaml", SEGMENTS)
    run = ml.run("low", project=blocks)
    replay = {"project": blocks, "task": "evaluate", "source_run_id": run.run_id}
    message = "The leaderboard units sets the segments of its entries. Remove the segments file"
    for request in (ml.validate, ml.run):
        with pytest.raises(ValueError, match=re.escape(message)):
            request("low", segments_file="review.yaml", **replay)
    assert ml.run("low", **replay).metrics == run.metrics

def test_a_segments_file_for_a_run_of_a_file_of_the_old_shape_is_scored(shop):
    board = {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"}
    write(shop, "leaderboard.yaml", board)
    write(shop, "low", config("low", **OLD))
    write(shop, "review.yaml", SEGMENTS)
    run = ml.run("low", project=shop)
    replay = {"project": shop, "task": "evaluate", "source_run_id": run.run_id}
    report = ml.run("low", segments_file="review.yaml", **replay)
    assert report.metrics == run.metrics
    assert set(report.table("segments", dimension="size").label) == {"big", "small"}

def test_how_the_file_reads_the_ranking_is_not_in_the_fingerprints(blocks):
    plain, _, _ = scored(blocks, "even")
    changes = {"segments": {"full_shelf": "stock > 4"}, "gates": [{"metric": "wape", "max": 0.5}]}
    changes |= {"tie_within": 0.2, "notes": "Another reading of the same ranking."}
    write(blocks, "leaderboard.yaml", {**BOARD, **changes})
    changed, _, _ = scored(blocks, "even")
    assert changed["ranking_reference"]["spec"] != plain["ranking_reference"]["spec"]
    assert prints(changed) == prints(plain) and key_of(changed) == key_of(plain)

def test_a_config_cannot_choose_the_positive_class(blocks):
    ROWS.assign(sold=[1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0]).to_parquet(blocks / "rows.parquet", index=False)
    dataset = {**BOARD["dataset"], "label": {"definition": "sold", "dtype": "int"}}
    board = {**BOARD, "dataset": dataset, "metrics": {"primary": "auc_pr"}, "gates": []}
    write(blocks, "leaderboard.yaml", board)

    def label(**extra):
        body = config("even", problem="binary", pipeline={"estimator": {"name": "logistic_regression"}})
        body["dataset"]["label"] = {"column": "sold", "horizon_days": 0, **extra}
        return body

    write(blocks, "even", label())
    plain, result, _ = scored(blocks, "even")
    # The default can be said.
    write(blocks, "even", label(positive_class=1))
    stated, again, _ = scored(blocks, "even")
    assert prints(stated) == prints(plain) and again.metrics == result.metrics
    message = r"dataset\.label\.positive_class = 0: The leaderboard units measures the positive class 1"
    write(blocks, "low", label(positive_class=0))
    with pytest.raises(ConfigError, match=rf"low\.yaml: {message}"):
        open_project(blocks).plan("low")
    write(blocks, "child", {"extends": "low.yaml", "model_name": "child", "profile": "local"})
    with pytest.raises(ConfigError, match=rf"low\.yaml: {message}"):
        open_project(blocks).plan("child")

def test_a_changed_copy_of_the_scoring_batch_is_scored_on_the_leaderboard(blocks):
    project = open_project(blocks)
    request = project.plan("low").request
    ctx = LocalTaskContext(project, request, task_dataset(project, request))
    model, _ = ctx.fit(ctx.training_data())
    batch = ctx.scoring_data("test")
    zeros = replace(batch, X=batch.X * 0)
    turned = replace(batch, X=batch.X[::-1], y=batch.y[::-1], context=batch.context[::-1])
    answers = replace(batch, y=batch.y * 0)
    # Of the five rows that count, the answers are 4, 0, 6, 10 and 0.
    for copy, rmse, bias in ((zeros, 30.4**0.5, -1), (turned, 1.2**0.5, -0.2), (answers, 1.2**0.5, -0.2)):
        report = ctx.evaluate(copy, model.predict(copy.X))
        assert report.counts == {"rows": 6, "counted_rows": 5}
        assert (report.scalars["rmse"], report.scalars["bias"]) == pytest.approx((rmse, bias))
    # Other rows are not those of the leaderboard.
    other = ctx.training_data().validation
    assert ctx.evaluate(other, model.predict(other.X)).counts == {"rows": 3}

def test_a_model_that_answers_for_another_class_is_refused_when_it_is_scored(blocks):
    # A project's own trainer can fit for another class, which the config does not show.
    ROWS.assign(sold=[1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0]).to_parquet(blocks / "rows.parquet", index=False)
    dataset = {**BOARD["dataset"], "label": {"definition": "sold", "dtype": "int"}}
    board = {**BOARD, "dataset": dataset, "metrics": {"primary": "auc_pr"}, "gates": []}
    write(blocks, "leaderboard.yaml", board)
    body = config("even", problem="binary", pipeline={"estimator": {"name": "logistic_regression"}})
    body["dataset"]["label"] = dataset["label"]
    write(blocks, "even", body)
    project = open_project(blocks)
    request = project.plan("even").request
    data = task_dataset(project, request)

    def evaluate(positive_class):
        schema = PredictionSchema("binary", ("probability",), (0, 1), positive_class)
        model = SimpleNamespace(output_schema=schema)
        ctx = LocalTaskContext(project, request, data, predictor=model)
        chance = pd.DataFrame({"probability": data.test.y * 1.0})
        return ctx.evaluate(data.test, Predictions(chance)).scalars

    assert evaluate(1) == evaluate(True) == {"auc_pr": 1.0}
    message = "The leaderboard units measures the positive class 1. This model answers for 0"
    with pytest.raises(ValueError, match=re.escape(message)):
        evaluate(0)


def test_the_old_shape_keeps_its_key_and_the_blocks_rank_two_configs(shop):
    write(shop, "leaderboard.yaml", {"name": "units", "version": 1, "reference": "low", "compare": "test_rows"})
    write(shop, "low", config("low", **OLD))
    before = ml.run("low", project=shop)
    assert before.metrics == {"test/rmse": pytest.approx((55 / 6) ** 0.5), "test/mae": pytest.approx(11 / 6)}
    assert before.headline.comparability_key == "65ec390d1acb2fc3f30989c2d7feef6e9f6d73a8c0c78e2bf07b04a2c5333632"
    (row,) = ml.leaderboard(project=shop)["entries"]
    assert not {"name", "kind", "segments", "failed_gates"} & set(row)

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
    # low is first and fails both gates. It keeps its place and says why.
    assert rows["low"]["failed_gates"] == [LOW_BIAS, LOW_SHELF]
    assert rows["even"]["failed_gates"] == [] and rows["even"]["tied_for_first"] is False
    roles = [("rmse", "primary"), ("bias", "auxiliary"), ("wape", "auxiliary")]
    assert found["metrics"] == [{"name": name, "role": role} for name, role in roles]
    assert found["rules"] == {"gates": BOARD["gates"], "tie_within": 0.01}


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
    assert (shelf.rows, shelf.actual, shelf.predicted) == (1, 2.0, 9.0)
    assert shelf.value == pytest.approx(3.5)
    assert result.metrics["test/rmse"] == pytest.approx((6 / 5) ** 0.5)


def test_a_run_on_the_validation_rows_scores_their_segments(blocks):
    write(blocks, "low", config("low", tasks={"train": {"score_on": "validation"}}))
    _, result, _ = scored(blocks, "low")
    table = result.tables["segments"]
    assert set(table["split"]) == {"validation"}
    rows = segment_rows(table)
    assert rows["all", "all", "rmse"].rows == 3
    # No validation row has an empty shelf.
    shelf = rows["segment", "empty_shelf", "bias"]
    assert (shelf.rows, shelf.status) == (0, "undefined")


def test_folds_get_the_segments_of_their_leaderboard(blocks):
    body = config("low", tasks={"cross_validation": {"folds": 2, "splitter": "random"}})
    source = {"uri": "rows.parquet", "train": "part != 'test'", "test": "part == 'test'"}
    body["dataset"]["source"] = source
    write(blocks, "low", body)
    _, result, _ = scored(blocks, "low", task="cross_validation")
    shelf = segment_rows(result.tables["segments"])["segment", "empty_shelf", "bias"]
    assert (shelf.value, shelf.std, shelf.valid_folds) == (pytest.approx(3.5), 0.0, 2)
    assert (shelf.actual, shelf.predicted) == (2.0, 9.0)
    folds = result.tables["fold_segments"]
    assert set(folds["fold"]) == {0, 1} and set(folds["label"]) == {"all", "empty_shelf"}


def test_a_segment_reads_a_column_that_nothing_else_reads(blocks):
    # No where, so only the segments ask for a column of the rows.
    board = {**BOARD, "metrics": {"primary": "rmse"}, "segments": {"high": "even > 4"}, "gates": []}
    write(blocks, "leaderboard.yaml", board)
    _, result, _ = scored(blocks, "low")
    high = segment_rows(result.tables["segments"])["segment", "high", "rmse"]
    # even is over 4 on t1 and t4, where low says 3 and 8 for 4 and 10.
    assert (high.rows, high.actual, high.predicted) == (2, 14.0, 11.0)


def test_the_segments_are_not_in_the_fingerprints_of_a_run(blocks):
    seen = []
    # even is a column that where does not read.
    for segments in (BOARD["segments"], None, {"high": "even > 4"}):
        board = {**BOARD, "segments": segments, "gates": BOARD["gates"][:1]}
        if segments is None:
            del board["segments"]
        write(blocks, "leaderboard.yaml", board)
        plan, result, evidence = scored(blocks, "low")
        assert ("segments" in result.tables) is (segments is not None)
        seen.append((prints(plan), evidence, key_of(plan)))
    assert seen[0] == seen[1] == seen[2]


def test_a_caller_can_leave_the_segments_of_the_leaderboard_out(blocks):
    project = open_project(blocks)
    request = project.plan("low").request
    ctx = LocalTaskContext(project, request, task_dataset(project, request))
    model, _ = ctx.fit(ctx.training_data())
    batch = ctx.scoring_data("test")
    predictions = model.predict(batch.X)
    assert "segments" in ctx.evaluate(batch, predictions).tables
    plain = ctx.evaluate(batch, predictions, include_segments=False)
    assert "segments" not in plain.tables and plain.scalars["rmse"] == pytest.approx(1.2**0.5)


@pytest.mark.parametrize(("where", "squared"), [("stock > 0", 1.6), (None, 8 / 6)])
def test_a_run_goes_on_without_segments_whose_column_is_gone(blocks, where, squared):
    metrics = {"primary": "rmse", "where": where}
    board = {**BOARD, "metrics": metrics, "segments": {"high": "low > 4"}, "gates": []}
    write(blocks, "leaderboard.yaml", board)
    project = open_project(blocks)
    # even is the reference, so nothing checks the file again after this plan.
    resolution = project.plan("even", request_id="even")
    ROWS.drop(columns=["low"]).to_parquet(blocks / "rows.parquet", index=False)
    with pytest.warns(UserWarning) as caught:
        data = task_dataset(project, resolution.request)
        plan = resolution.execution_plan(data)
        bind_board(project, resolution, plan, None, None)
        result, _ = execute_task(project, resolution.request, data, plan)
    (warning,) = caught
    message = str(warning.message)
    assert message.startswith("The segments of units will not be scored: segments.high: ")
    assert "'low'" in message
    assert result.metrics["test/rmse"] == pytest.approx(squared**0.5)
    assert "segments" not in result.tables


def test_a_segment_can_read_the_answer(blocks):
    write(blocks, "leaderboard.yaml", {**BOARD, "segments": {"sold": "units > 0"}, "gates": []})
    _, result, _ = scored(blocks, "low")
    sold = segment_rows(result.tables["segments"])["segment", "sold", "rmse"]
    # t1, t3, t4 and t5 sold, also t5, which where leaves out of the metrics.
    assert (sold.rows, sold.actual, sold.predicted) == (4, 22.0, 25.0)


# What low fails of BOARD: its bias on the rows that count, and on the empty shelf.
LOW_BIAS = {"metric": "bias", "value": pytest.approx(-0.2), "min": -0.1, "max": 0.1}
LOW_SHELF = {"metric": "bias", "segment": "empty_shelf", "value": pytest.approx(3.5), "min": -0.5, "max": 0.5}


def test_a_gate_on_a_segment_reads_the_saved_scores(blocks):
    for name in ("low", "even"):
        ml.run(name, project=blocks)
    board = ml.leaderboard(project=blocks)
    low, even = board["entries"]  # low ranks first: it has the lower rmse on the rows that count
    assert (low["name"], low["kind"], low["rank"], low["segments"]) == ("low", "saved forecast", 1, "scored")
    assert low["failed_gates"] == [LOW_BIAS, LOW_SHELF]
    assert even["failed_gates"] == [] and even["segments"] == "scored"
    assert all("status" not in gate for gate in board["rules"]["gates"])
    # The file gets one more segment: no run has a report of it yet.
    write(blocks, "leaderboard.yaml", {**BOARD, "segments": {**BOARD["segments"], "full": "stock >= 5"}})
    low, even = ml.leaderboard(project=blocks)["entries"]
    assert low["segments"] == even["segments"] == "not scored yet"
    assert low["failed_gates"] == [LOW_BIAS]
    # A file without segments says nothing of them.
    plain = {key: value for key, value in BOARD.items() if key != "segments"}
    write(blocks, "leaderboard.yaml", {**plain, "gates": BOARD["gates"][:1]})
    low, _ = ml.leaderboard(project=blocks)["entries"]
    assert low["name"] == "low" and "segments" not in low


def test_an_entry_that_fails_a_gate_on_a_segment_is_not_in_the_tie(blocks):
    # No gate on the rows that count, and both are within half of the best.
    write(blocks, "leaderboard.yaml", {**BOARD, "gates": BOARD["gates"][1:], "tie_within": 0.5})
    for name in ("low", "even"):
        ml.run(name, project=blocks)
    low, even = ml.leaderboard(project=blocks)["entries"]
    assert low["failed_gates"] == [LOW_SHELF]
    assert (low["tied_for_first"], even["tied_for_first"]) == (False, False)
    # Without the gate they are a tie.
    write(blocks, "leaderboard.yaml", {**BOARD, "gates": [], "tie_within": 0.5})
    assert [row["tied_for_first"] for row in ml.leaderboard(project=blocks)["entries"]] == [True, True]


def test_the_kind_of_an_entry_comes_from_its_plan(blocks):
    for name in ("low", "even"):
        ml.run(name, project=blocks)
    project = open_project(blocks)
    store = ResultStore(project.results_path, project.marker.project_name)
    changes = {
        "low": {"pipeline": {"estimator": {"name": "linear_regression"}}},
        "even": {"entry": {"kind": "package", "name": "shelf"}},
    }
    with store._connection(write=True) as db:
        for template, change in changes.items():
            db.execute(
                "UPDATE runs SET plan=json_merge_patch(plan, ?) WHERE template=?",
                [json.dumps(change), template],
            )
    low, even = ml.leaderboard(project=blocks)["entries"]
    assert (low["name"], low["kind"]) == ("low", "model")
    assert (even["name"], even["kind"]) == ("even", "package")


def test_reports_that_cannot_be_read_do_not_break_the_ranking(blocks, monkeypatch, caplog):
    ml.run("low", project=blocks)
    ml.run("even", project=blocks)

    def broken(*args):
        raise duckdb.BinderException("no such column")

    monkeypatch.setattr(ResultStore, "segment_scores", broken)
    low, even = ml.leaderboard(project=blocks)["entries"]
    assert (low["rank"], even["rank"]) == (1, 2)
    assert low["segments"] == even["segments"] == "not scored yet"
    assert low["failed_gates"] == [LOW_BIAS]
    assert "no such column" in caplog.text

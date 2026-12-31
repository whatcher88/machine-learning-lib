"""A leaderboard file with blocks says how every config of its folder is measured."""

import json
import os
import re

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from machine_learning_lib.backends.execution import execute_task
from machine_learning_lib.backends.planning import bind_board, task_dataset
from machine_learning_lib.config import ConfigError, open_project
from machine_learning_lib.ranking import Reference
from machine_learning_lib.types import BoardSpec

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
        where="stock > 0", auxiliary=("bias", "wape"),
    )
    assert resolution.sources["evaluation.metrics.1.name"].name == "leaderboard.yaml"
    assert request.options.outputs["predictions"] is True
    assert request.options.outputs["training_history"] == "selected"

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
        ({"metrics": {"primary": "rmse", "auxiliary": ["unit_forecast"]}, "gates": []}, "metrics.auxiliary.*unit_forecast"),
        ({"metrics": {"primary": "rmse", "auxiliary": ["biass"]}, "gates": []}, "metrics.auxiliary.*biass"),
        ({"metrics": {**BOARD["metrics"], "where": "shelf > 0"}}, "metrics.where.*shelf"),
        ({"segments": {"empty_shelf": "stock <= 'none'"}}, "segments.empty_shelf"),
        ({"dataset": {"source": {"uri": "rows.parquet"}}}, "dataset.key"),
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

def test_a_board_keeps_a_history_that_is_set_and_asks_none_of_an_evaluation(blocks):
    write(blocks, "low", config("low", tasks={"train": {"outputs": {"training_history": False}}}))
    project = open_project(blocks)
    assert project.plan("low").request.options.outputs["training_history"] is False
    outputs = project.plan("low", task="evaluate").request.options.outputs
    assert outputs == {"predictions": True}
    assert project.board_uri("low") is None

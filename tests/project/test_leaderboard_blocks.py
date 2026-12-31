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
from machine_learning_lib.config import open_project
from machine_learning_lib.ranking import Reference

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

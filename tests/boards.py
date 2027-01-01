"""A shop of made-up rows, a leaderboard with blocks, a report and a tracker, for several tests.

conftest.py offers the fixtures shop and blocks to every test.
"""

import os
from copy import deepcopy

import pandas as pd
import pytest
import yaml

from machine_learning_lib.backends.execution import execute_task
from machine_learning_lib.backends.planning import bind_board, task_dataset
from machine_learning_lib.config import open_project
from machine_learning_lib.evaluation import segment_definition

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

PAIRS = [["empty_shelf", "stock <= 0"]]
DEFINITION = segment_definition(PAIRS)

def config(name, **extra):
    """A config that gives the column of its name as the forecast."""
    dataset = {"source": dict(SOURCE), "key": ["row_id"], "features": [name]}
    dataset["label"] = {"definition": "units", "dtype": "float"}
    body = {"model_name": name, "profile": "local", "problem": "regression", "dataset": dataset}
    return {**body, "pipeline": {"estimator": {"name": "finished_forecast"}}, "trainer": {"seed": 1}, **extra}

def write(root, name, body):
    path = root / (name if name.endswith(".yaml") else f"configs/{name}.yaml")
    path.write_text(yaml.safe_dump(body))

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

class MemoryTracker:
    def __init__(self):
        self.records = {}
        self.writes = []

    def lookup(self, project_name, run_id):
        return deepcopy(self.records.get((project_name, run_id)))

    def write(self, record):
        key = record["project_name"], record["run_id"]
        self.writes.append(key)
        if key in self.records:
            raise ValueError("duplicate write")
        self.records[key] = deepcopy(record)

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

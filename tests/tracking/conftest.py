"""All tracking tests use temporary stores and in-process providers."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from machine_learning_lib.results import ResultStore
from machine_learning_lib.types import Headline, TaskResult


@pytest.fixture
def examples():
    path = Path(__file__).parents[1] / "fixtures/experiments/summaries-v1.json"
    return json.loads(path.read_text())


@pytest.fixture
def store(tmp_path):
    return ResultStore(tmp_path / "local.duckdb", "example")


@pytest.fixture
def persist(store, example_request, examples):
    def insert(key, *, plan=None, tables=None, run_id=None, **changes):
        row = next(r for r in examples["runs"] if r["run_id"] == key)
        request = replace(
            example_request, task=row["task"], request_id=run_id or row["request_id"]
        )
        resolved = {
            "leaderboard": {"name": "units", "version": 1, "enabled": True},
            "log_to_leaderboard": row["log_to_leaderboard"],
            "agent": row["agent"],
            "trainer": {"seed": 42},
            "fingerprints": {"scoring": "frozen"},
            **(plan or {}),
        }
        result = TaskResult(
            row["metrics"],
            selected_point=row["selected_point"],
            headline=Headline(**row["headline"]) if row["headline"] else None,
            tables=tables or {},
        )
        return store.persist(
            run_id or key, request, replace(result, **changes), plan=resolved
        )

    return insert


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
def tracker():
    return MemoryTracker()

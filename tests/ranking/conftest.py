"""Build real plans in the copied consumer. No user cache or project is opened."""

import sys

import pytest

from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.ranking import freeze
from machine_learning_lib.results._database import connection


@pytest.fixture
def project(example_project, monkeypatch):
    monkeypatch.syspath_prepend(str(example_project / "src"))
    path = example_project / "templates/example.baseline.yaml"
    path.write_text(path.read_text() + "leaderboard: {name: units}\n")
    before = set(sys.modules)
    try:
        yield open_project(example_project)
    finally:
        for module in set(sys.modules) - before:
            if module.split(".")[0] == "example_ml":
                del sys.modules[module]


@pytest.fixture
def build(project):
    def resolve(task="train", request_id="baseline"):
        resolution = project.plan("example.baseline", task=task, request_id=request_id)
        request = resolution.request
        data = load_dataset(
            request.dataset,
            cv=request.options.parameters if task == "cross_validation" else None,
        )
        plan = resolution.execution_plan(data, package_digest="test-wheel")
        return plan, request, data

    return resolve


@pytest.fixture
def plan(build):
    return build()[0]


@pytest.fixture
def config():
    return {
        "name": "units",
        "version": 1,
        "reference": "example.baseline",
        "score_on": "test",
        "select_on": "validation",
        "fold_aggregation": "mean",
        "vary": ["model_name", "pipeline.estimator", "trainer.seed", "evaluation.segments"],
        "budget": {"runs_per_agent": 5, "seconds_per_run": 1800, "backend": "local"},
    }


@pytest.fixture
def reference(config, plan):
    return freeze(config, plan)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "results.duckdb"

    def connect(*, write=True):
        return connection(path, "example", write=write)

    return connect

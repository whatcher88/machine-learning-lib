"""A real YAML run and the Python read API share the tracking snapshot."""

import os
from dataclasses import asdict

import pytest

import machine_learning_lib as ml
from machine_learning_lib.api.locations import result_store
from machine_learning_lib.tracking import fold_summary, lookup_run, publish


def test_managed_cv_round_trip(example_project, tmp_path, tracker):
    project = ml.project(example_project)
    result = ml.run(
        "example.baseline",
        project=project,
        task="cross_validation",
        request_id="tracked-cv",
        log_to_leaderboard=False,
        cache_dir=os.environ.get("ML_TEST_CACHE", tmp_path / "cache"),
    )
    store = result_store(project)
    key = result.run_id
    assert publish(store, tracker, key)["status"] == "confirmed"
    inspected = ml.inspect_run(key, project=project)
    local = lookup_run(store, key)
    remote = tracker.lookup("example", key)
    assert (
        remote["headline"]
        == local["headline"]
        == inspected["headline"]
        == asdict(result.headline)
    )
    assert remote["metrics"] == result.metrics
    assert remote["fingerprints"] == inspected["plan"]["fingerprints"]
    assert remote["seed"] == inspected["plan"]["trainer"]["seed"]
    assert not remote["log_to_leaderboard"]
    assert remote["headline"]["comparability_key"] is None
    assert (
        fold_summary(store, key)["test_scores"]
        == result.table("folds")["test/units_mae"].tolist()
    )


class Journal:
    """Record what the provider learns while a run is in progress."""

    def __init__(self, error=None):
        self.events = []
        self.records = {}
        self.error = error

    def start(self, record):
        self._add(record)

    def write(self, record):
        self._add(record)
        self.records[record["run_id"]] = record

    def lookup(self, project_name, run_id):
        return self.records.get(run_id)

    def _add(self, record):
        if self.error:
            raise self.error
        self.events.append((record["run_id"], record["status"]))


@pytest.fixture
def options(example_project, tmp_path):
    cache = os.environ.get("ML_TEST_CACHE", tmp_path / "cache")
    return {"project": ml.project(example_project), "cache_dir": cache, "log_to_leaderboard": False}


def test_provider_sees_the_run_before_and_after_the_fit(options):
    tracker = Journal()
    result = ml.run("example.baseline", tracker=tracker, **options)
    assert tracker.events == [(result.run_id, "running"), (result.run_id, "completed")]


def test_provider_sees_a_failed_fit(options, monkeypatch):
    from machine_learning_lib.backends import local

    def broken(work):
        raise RuntimeError("simulated interruption")

    tracker = Journal()
    monkeypatch.setattr(local, "read_result", broken)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        ml.run("example.baseline", tracker=tracker, **options)
    assert [status for _, status in tracker.events] == ["running", "failed"]


def test_unsent_run_is_saved_and_reported(options, caplog):
    result = ml.run("example.baseline", tracker=Journal(ConnectionError("private")), **options)
    assert result.status == "completed"
    assert f"ml publish {result.run_id}" in caplog.text
    assert "ConnectionError" in caplog.text and "private" not in caplog.text

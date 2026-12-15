"""A real YAML run and the Python read API share the tracking snapshot."""

import os
from dataclasses import asdict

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
    assert remote["config"]["trainer"] == inspected["plan"]["trainer"]
    assert not remote["log_to_leaderboard"]
    assert remote["headline"]["comparability_key"] is None
    assert (
        fold_summary(store, key)["test_scores"]
        == result.table("folds")["test/units_mae"].tolist()
    )

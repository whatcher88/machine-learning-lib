"""Installed-worker acceptance checks for the three Milestone 3 workstreams."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib.util import find_spec
from shutil import copytree

import pytest

import machine_learning_lib as ml
from machine_learning_lib.api.locations import result_store

MODEL = "example.search"


class Tracker:
    def __init__(self):
        self.records = {}
        self.down = False

    def write(self, record):
        assert record["run_id"] not in self.records
        self.records[record["run_id"]] = deepcopy(record)

    def lookup(self, project_name, run_id):
        assert project_name == "example"
        if self.down:
            raise ConnectionError("offline")
        return self.records.get(run_id)


@pytest.fixture
def project(example_project, monkeypatch, tmp_path):
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    return ml.project(example_project)


def cli(project, *args, data=None):
    proc = subprocess.run(
        [sys.executable, "-I", "-m", "machine_learning_lib", *args, "--json"],
        cwd=project.root,
        check=False,
        capture_output=True,
        text=True,
        input=data,
        env={**os.environ, "ML_PROJECT": str(project.root)},
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_managed_leaderboard_search_findings_and_scoped_sync(project, tmp_path):
    other = ml.project(copytree(project.root, tmp_path / "other"))
    tracker = Tracker()
    assert cli(project, "db", "status")["schema_version"] is None
    assert "validation_curves" in {r["name"] for r in cli(project, "components", "--kind", "task")}
    baseline = project.run(MODEL, agent="a", request_id="baseline", tracker=tracker)
    assert (
        baseline.experiment_id
        and tracker.records[baseline.run_id]["experiment_id"] == baseline.experiment_id
    )
    flags = (
        "--task",
        "validation_curves",
        "--request-id",
        "curve",
        "--agent",
        "b",
        "--experiment-id",
        "try-grid",
        "--hypothesis",
        "Will varying regularization help?",
        "--baseline-run-id",
        baseline.run_id,
        "--max-runs",
        "2",
    )
    preview = cli(project, "validate", MODEL, "--show-resolved", *flags)
    assert preview["log_to_leaderboard"]
    assert preview["experiment_id"] == "try-grid"
    assert len(ml.list_experiments(project=project)) == 1
    assert len(ml.list_runs(project=project)) == 1
    row = cli(project, "run", MODEL, *flags)
    key = row["run_id"]
    assert row["experiment_id"] == "try-grid"
    assert cli(project, "runs", "--experiment-id", "try-grid")[0]["run_id"] == key
    assert cli(project, "inspect", key)["plan"] == preview
    assert row["headline"]["comparability_key"] == baseline.headline.comparability_key
    assert row["diagnostics"]["ranking"]["eligible"]
    assert row["model_uri"] is None
    assert len(cli(project, "table", key, "folds", "--limit", "4")) == 4
    folds = project.get_run(key).table("folds")
    assert len(folds) == 6 and folds.selected.sum() == 2
    assert folds.loc[~folds.selected, "test/units_mae"].isna().all()
    assert len(ml.fold_summary(key, project=project)["test_scores"]) == 2
    receipt = ml.publish(key, project=project, tracker=tracker)
    assert receipt["status"] == "confirmed" and "segments" not in receipt
    assert tracker.records[key]["headline"] == row["headline"]
    local = cli(project, "leaderboard", "units")
    remote = ml.leaderboard("units", project=project, source="wandb", tracker=tracker)
    assert local["baseline_run_id"] == baseline.run_id
    assert local["entries"][1]["experiment_id"] == "try-grid"
    assert [(e["run_id"], e["rank"]) for e in remote["entries"]] == [(baseline.run_id, 1), (key, 2)]
    assert [a["attempts"] for a in local["agents"]] == [1, 1]
    comparison = cli(project, "compare", key, baseline.run_id, "--segments")
    assert comparison["segments"]["candidate"]
    delta = row["headline"]["value"] - baseline.headline.value
    assert comparison["delta"] == pytest.approx(delta)
    finding = {
        "finding_id": "review",
        "author": "b",
        "baseline_run_id": baseline.run_id,
        "conclusion": "The validation winner had greater test MAE than the baseline.",
        "evidence": {"metric": "test/units_mae", "delta": 99, "tables": ["folds"]},
    }
    report = cli(project, "report", key, "--stdin", data=json.dumps(finding))
    assert report["evidence"]["delta"] == pytest.approx(delta)
    assert cli(project, "findings", "--run-id", key)[0]["finding_id"] == "review"
    assert cli(project, "runs", "--template", MODEL, "--limit", "1")[0]["run_id"] == key
    assert "runs" in cli(project, "db", "schema")
    synced = cli(other, "sync", "--from-project", str(project.root), "--template", MODEL)
    assert [r["status"] for r in synced] == ["imported", "imported"], synced
    entries = ml.leaderboard("units", project=other)["entries"]
    assert entries == cli(project, "leaderboard", "units")["entries"]
    assert [e["findings"] for e in entries] == [[], [finding["conclusion"]]]
    assert ml.findings(key, project=other)[0]["evidence"] == report["evidence"]
    assert ml.sync(project=other, from_project=project, run_id=key)[0]["status"] == "refreshed"
    assert len(ml.list_runs(project=other)) == 2
    assert ml.get_experiment("try-grid", project=other)["baseline_run_id"] == baseline.run_id
    again = project.run(MODEL, experiment_id="try-grid", agent="c", request_id="final")
    group = cli(project, "experiment", "try-grid")
    assert group["hypothesis"] == "Will varying regularization help?"
    assert group["run_count"] == group["max_runs"] == 2
    assert {r["run_id"] for r in group["runs"]} == {again.run_id, key}
    assert len(cli(project, "experiments", "--status", "open")) == 2
    with pytest.raises(ValueError, match="budget"):
        project.validate(MODEL, experiment_id="try-grid", request_id="extra")
    finished = cli(
        project,
        "finish-experiment",
        "try-grid",
        "--best-run-id",
        again.run_id,
        "--conclusion",
        "Keep the baseline.",
    )
    assert finished["status"] == "completed"
    assert (
        project.run(MODEL, experiment_id="try-grid", agent="c", request_id="final").run_id
        == again.run_id
    )
    tracker.records[baseline.run_id]["headline"]["value"] = 999
    checked = ml.leaderboard("units", project=project, source="wandb", tracker=tracker)
    assert checked["entries"][0]["run_id"] == key
    assert checked["entries"][0]["rank"] == 1
    disputed = next(e for e in checked["entries"] if e["run_id"] == baseline.run_id)
    assert disputed["reason"] == "tracking_disputed"


def test_closing_an_experiment_sends_its_conclusion(project):
    tracker = Tracker()
    run = project.run(MODEL, experiment_id="study", agent="a", tracker=tracker)
    assert [r["task"] for r in tracker.records.values()] == ["train"]
    outcome = {"conclusion": "Keep it.", "best_run_id": run.run_id, "project": project}
    tracker.down = True
    assert ml.finish_experiment("study", tracker=tracker, **outcome)["status"] == "completed"
    assert len(tracker.records) == 1
    tracker.down = False
    receipt = ml.publish(experiment_id="study", project=project, tracker=tracker)
    assert receipt["status"] == "confirmed"
    assert tracker.records[receipt["run_id"]]["experiment"]["conclusion"] == "Keep it."
    for wrong in ({}, {"run_id": run.run_id, "experiment_id": "study"}):
        with pytest.raises(ValueError, match="Select one"):
            ml.publish(project=project, tracker=tracker, **wrong)


def test_competition_retry_budget_and_provider_recovery(project, monkeypatch, tmp_path):
    path = project.leaderboards / "units.yaml"
    path.write_text(path.read_text().replace("runs_per_agent: 8", "runs_per_agent: 2"))
    other = ml.project(copytree(project.root, tmp_path / "second"))
    tracker = Tracker()
    store = result_store(project)
    options = {
        "task": "cross_validation",
        "agent": "worker",
        "tracker": tracker,
        "request_id": "repeat",
    }
    with monkeypatch.context() as temporary:

        def interrupted(*args, **kwargs):
            raise RuntimeError("simulated interruption")

        temporary.setattr(type(store), "persist", interrupted)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            project.run(MODEL, **options)
    failed = ml.list_runs(project=project)[0]["run_id"]
    assert tracker.records[failed]["status"] == "failed"
    tracker.down = True
    result = project.run(MODEL, retry_failed=True, **options)
    assert result.run_id != failed
    assert store.get_run(failed).status == "failed"
    assert result.diagnostics["ranking"]["retry_of"] == failed
    assert ml.db_status(project=project)["pending_publications"][0]["run_id"] == result.run_id
    tracker.down = False
    assert ml.publish(result.run_id, tracker=tracker, project=project)["status"] == "confirmed"
    assert project.run(MODEL, **options).run_id == result.run_id
    assert len(tracker.records) == 2
    board = ml.leaderboard("units", project=project)
    assert board["agents"][0]["attempts"] == 2
    receipt = ml.sync(project=other, from_project=project, run_id=result.run_id)
    assert receipt[0]["status"] == "imported"
    imported = ml.leaderboard("units", project=other)
    assert imported["agents"][0]["attempts"] == 2
    assert imported["entries"][0]["retry_of"] == failed
    with pytest.raises(ValueError, match="budget exhausted"):
        other.validate(MODEL, agent="worker")
    with pytest.raises(ValueError, match="budget exhausted"):
        project.validate(MODEL, agent="worker")
    with pytest.raises(ValueError, match="budget exhausted"):
        project.run(MODEL, agent="worker")
    assert len(ml.list_runs(project=project)) == 2
    opted_out = project.run(MODEL, agent="worker", log_to_leaderboard=False, tracker=tracker)
    assert opted_out.diagnostics["ranking"]["reason"] == "opted_out"
    assert not tracker.records[opted_out.run_id]["log_to_leaderboard"]
    assert ml.leaderboard("units", project=project)["agents"][0]["attempts"] == 2


@pytest.mark.parametrize(
    "task",
    [
        "feature_selection",
        "learning_curves",
        "time_learning_curves",
        "adversarial_validation",
        "tune",
    ],
)
def test_installed_experiment_dispatch(project, task):
    if task == "tune" and not find_spec("optuna"):
        pytest.skip("optional Optuna")
    result = project.run(MODEL, task=task)
    assert result.model_uri is None
    if task == "adversarial_validation":
        assert result.headline is None and "drift" in result.artifacts
        assert not result.diagnostics["ranking"]["eligible"]
    else:
        assert result.headline.comparability_key
        assert result.diagnostics["ranking"]["eligible"]
        assert result.table("folds").selected.sum() == 2


def test_two_cli_clients_rank_only_actual_scored_rows(project):
    base = project.templates / "base.yaml"
    base.write_text(
        base.read_text().replace("seed: 42", 'seed: 42\n  filters: {eval: ["visits > 1"]}')
    )
    path = project.templates / "example.search.yaml"
    path.write_text(path.read_text().replace("  train:", "  train:\n    log_to_leaderboard: false"))
    assert not project.validate(MODEL)["log_to_leaderboard"]

    def submit(agent):
        return cli(project, "run", MODEL, "--agent", agent, "--leaderboard", "--request-id", agent)

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(submit, ("client-a", "client-b")))
    board = cli(project, "leaderboard", "units")
    assert [entry["rank"] for entry in board["entries"]] == [1, 1]
    assert {r["run_id"] for r in board["entries"]} == {r["run_id"] for r in runs}
    assert {agent["agent"] for agent in board["agents"]} == {"client-a", "client-b"}
    tracker = Tracker()
    for run in runs:
        key = run["run_id"]
        plan = result_store(project).get_plan(key)
        assert len(plan["partitions"]["partitions"]["test"]) == 4
        assert len(plan["scored_keys"]) == run["diagnostics"]["counts"]["rows"] == 3
        assert ml.publish(key, project=project, tracker=tracker)["status"] == "confirmed"
        assert "scored_keys" not in tracker.records[key]

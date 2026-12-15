from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from machine_learning_lib.results import ResultStore
from machine_learning_lib.tracking import (
    pending_publications,
    publish,
    reconcile,
    tracking_state,
)


def test_one_publication_per_shared_attempt(
    examples, store, tracker, persist, tmp_path, example_request
):
    for row in examples["runs"]:
        key = row["run_id"]
        origin = store
        if row["status"] == "failed":
            # The synthetic fixture supplies fixed IDs. Managed retry coverage
            # in test_experiments uses the actual generated IDs in a single store.
            origin = ResultStore(tmp_path / "failed.db", store.project_name)
            request = replace(
                example_request, task=row["task"], request_id=row["request_id"]
            )
            key, _ = origin.reserve(
                request,
                {
                    "agent": row["agent"],
                    "leaderboard": {"name": "units", "enabled": True},
                },
            )
            origin.fail(key, "fit interrupted")
            row = {**row, "run_id": key}
        else:
            persist(key)
        assert publish(origin, tracker, key)["status"] == "confirmed"
        assert publish(origin, tracker, key)["status"] == "confirmed"
        remote = tracker.lookup("example", key)
        assert {k: remote[k] for k in row} == row
        assert "rank" not in remote
    assert tracker.lookup("example", "unknown") is None
    assert tracker.lookup("unrelated", "baseline") is None
    assert len(tracker.writes) == len(examples["runs"])


def test_only_one_writer_across_clients(store, persist, tracker):
    persist("retry", diagnostics={"ranking": {"eligible": True, "tie_break": [1.2]}})
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: publish(store, tracker, "retry"), range(8)))
    assert {r["status"] for r in results} == {"confirmed"}
    assert tracker.writes == [("example", "retry")]
    assert tracker.lookup("example", "retry")["ranking"] == {
        "eligible": True,
        "tie_break": [1.2],
    }


@pytest.mark.parametrize("after_write", [True, False])
def test_pending_retry_without_refit_or_duplicate(
    store, persist, tracker, after_write, monkeypatch
):
    persist("private")
    write = tracker.write

    def interrupt(record):
        assert tracking_state(store, "private")["status"] == "pending"
        if after_write:
            write(record)
        raise TimeoutError("sensitive details")

    with monkeypatch.context() as patch:
        patch.setattr(tracker, "write", interrupt)
        pending = publish(store, tracker, "private")
    assert pending == tracking_state(store, "private")
    assert pending_publications(store) == [pending]
    assert pending["status"] == "pending" and pending["error"] == "TimeoutError"
    assert reconcile(store, tracker, "private")["status"] == (
        "confirmed" if after_write else "pending"
    )
    assert len(tracker.writes) == int(after_write)
    assert publish(store, tracker, "private")["status"] == "confirmed"
    assert tracker.writes == [("example", "private")]
    assert pending_publications(store) == []
    assert tracker.lookup("example", "private")["log_to_leaderboard"] is False


@pytest.mark.parametrize("field", ["headline", "metrics", "log_to_leaderboard"])
def test_remote_drift_is_disputed_and_never_overwrites_local(
    store, tracker, persist, field
):
    original = persist("private")
    publish(store, tracker, "private")
    remote = tracker.records["example", "private"]
    remote[field] = {"metrics": {}, "headline": None, "log_to_leaderboard": True}[field]
    assert reconcile(store, tracker, "private")["status"] == "disputed"
    assert publish(store, tracker, "private")["status"] == "disputed"
    assert store.get_run("private") == original
    assert store.get_plan("private")["log_to_leaderboard"] is False
    assert len(tracker.writes) == 1


def test_failed_attempt_and_late_report(store, tracker, example_request):
    run_id, _ = store.reserve(replace(example_request, task="tune"), {})
    with pytest.raises(ValueError, match="running"):
        publish(store, tracker, run_id)
    store.fail(run_id, "fit interrupted")
    assert publish(store, tracker, run_id)["status"] == "confirmed"
    failed = tracker.lookup("example", run_id)
    assert failed["failure"] == "fit interrupted" and failed["status"] == "failed"
    assert failed["headline"] is None and not failed["log_to_leaderboard"]
    report = store.record_finding(run_id, {"finding_id": "review", "author": "human"})
    receipt = publish(store, tracker, run_id, finding_id="review")
    linked = tracker.lookup("example", receipt["run_id"])
    assert linked["task"] == "report" and linked["source_run_id"] == run_id
    assert not linked["log_to_leaderboard"] and linked["headline"] is None
    assert linked["finding"] == report
    assert publish(store, tracker, run_id, finding_id="review")["status"] == "confirmed"
    assert tracker.lookup("example", run_id) == failed and len(tracker.writes) == 2
    with pytest.raises(KeyError):
        publish(store, tracker, run_id, finding_id="missing")


def test_evaluation_replay_links_without_competing(
    store, example_request, example_result, tracker
):
    plan = {
        "source_run_id": "train-1",
        "log_to_leaderboard": True,
        "leaderboard": {"name": "board", "enabled": True},
    }
    store.persist(
        "replay", replace(example_request, task="evaluate"), example_result, plan=plan
    )
    publish(store, tracker, "replay")
    replay = tracker.lookup("example", "replay")
    assert replay["source_run_id"] == "train-1"
    assert not replay["log_to_leaderboard"]


def test_processes_share_the_attempt_lock(tmp_path, store, persist):
    import subprocess
    import sys

    persist("cv")
    code = """
import json, sys, time
from pathlib import Path
from machine_learning_lib.results import ResultStore
from machine_learning_lib.tracking import publish

store = ResultStore(Path(sys.argv[1]), "example")
target = Path(sys.argv[2])

class Provider:
    def lookup(self, project_name, run_id):
        return json.loads(target.read_text()) if target.exists() else None

    def write(self, record):
        # Release the interpreter while another publisher can race the lookup.
        time.sleep(0.1)
        with target.open("x") as stream:
            json.dump(record, stream)

print(publish(store, Provider(), "cv")["status"])
"""

    def submit(_):
        return subprocess.run(
            [
                sys.executable,
                "-I",
                "-W",
                "error",
                "-c",
                code,
                str(store.path),
                str(tmp_path / "record"),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        ).stdout.strip()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(submit, range(2))) == ["confirmed", "confirmed"]

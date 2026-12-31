from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from boards import segments_table

from machine_learning_lib.results import ResultStore, _experiments
from machine_learning_lib.results._tables import canonical
from machine_learning_lib.tracking import (
    db_status,
    never_sent,
    pending_publications,
    publish,
    publish_experiment,
    reconcile,
    tracking_state,
)
from machine_learning_lib.tracking.records import segments_id, segments_record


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
    assert "failure" not in failed and failed["status"] == "failed"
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


def test_conclusion_is_sent_after_the_runs(store, persist, tracker, monkeypatch, caplog):
    """The runs are already published. The conclusion comes later and stays separate from them."""
    plan = {"experiment_id": "study", "hypothesis": "Does it help?"}
    run_id = persist("baseline", plan=plan).run_id
    publish(store, tracker, run_id)
    sent = tracker.lookup("example", run_id)
    with pytest.raises(ValueError, match="no conclusion yet"):
        publish_experiment(store, tracker, "study")
    with pytest.raises(KeyError):
        publish_experiment(store, tracker, "missing")
    _experiments.finish(
        store,
        "study",
        status="completed",
        conclusion="Keep it.",
        best_run_id=run_id,
        next_experiment="More rows?",
    )
    with monkeypatch.context() as offline:
        offline.setattr(tracker, "write", lambda record: 1 / 0)
        assert publish_experiment(store, tracker, "study")["status"] == "pending"
    assert "ml publish --experiment-id study" in caplog.text
    assert db_status(store)["pending_publications"][0]["experiment_id"] == "study"
    receipt = publish_experiment(store, tracker, "study")
    assert receipt["status"] == "confirmed"
    assert publish_experiment(store, tracker, "study")["status"] == "confirmed"
    record = tracker.lookup("example", receipt["run_id"])
    outcome = record["experiment"]
    assert (outcome["conclusion"], outcome["best_run_id"]) == ("Keep it.", run_id)
    assert outcome["next_experiment"] == "More rows?" and outcome["hypothesis"] == "Does it help?"
    assert record["headline"] is None and not record["log_to_leaderboard"]
    assert len(tracker.writes) == 2 and tracker.lookup("example", run_id) == sent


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


def test_never_sent_names_what_to_publish(store, persist, tracker):
    empty = {"runs": [], "findings": [], "experiments": []}
    assert never_sent(store) == empty
    persist("baseline", plan={"experiment_id": "study"})
    key = "review"
    store.record_finding("baseline", {"finding_id": key, "author": "me", "conclusion": "Good."})
    assert never_sent(store) == {
        "runs": ["baseline"],
        "findings": [{"run_id": "baseline", "finding_id": key}],
        "experiments": [],  # It is still open, so there is no conclusion to send.
    }
    _experiments.finish(
        store, "study", status="completed", conclusion="Keep it.",
        best_run_id=None, next_experiment=None,
    )
    assert never_sent(store)["experiments"] == ["study"]
    publish(store, tracker, "baseline")
    publish(store, tracker, "baseline", finding_id=key)
    publish_experiment(store, tracker, "study")
    assert never_sent(store) == empty


def test_a_report_by_segment_is_sent_once_and_rebuilds_the_same(store, persist, tracker):
    persist("baseline")
    table = segments_table()
    definition = table["definition_digest"].iloc[0]
    store.save_segment_scores("baseline", table)
    record = segments_record(store, "baseline", definition)
    assert record["run_id"] == segments_id(store, "baseline", definition) != "baseline"
    assert (record["task"], record["source_run_id"], record["definition"]) == ("segments", "baseline", definition)
    assert record["scores"]["all"] == {"rows": 5, "actual": 20.0, "predicted": 16.0, "metrics": {"rmse": 7.0}}
    assert record["scores"]["segments"]["empty_shelf"]["metrics"] == {"rmse": None}
    assert (record["leaderboard"], record["template"]) == ("units", "example.baseline")
    receipt = publish(store, tracker, "baseline", definition=definition)
    assert receipt["status"] == "confirmed"
    assert (receipt["source_run_id"], receipt["definition"]) == ("baseline", definition)
    # Saved again, the rows get a new time and the record is the same, byte for byte.
    store.save_segment_scores("baseline", table)
    assert canonical(segments_record(store, "baseline", definition)) == canonical(record)
    assert publish(store, tracker, "baseline", definition=definition)["status"] == "confirmed"
    assert tracker.writes == [("example", record["run_id"])]
    assert reconcile(store, tracker, "baseline", definition=definition)["status"] == "confirmed"
    # Other scores under the same ID are a dispute, and W&B keeps the first.
    store.save_segment_scores("baseline", segments_table(value=8.0))
    assert publish(store, tracker, "baseline", definition=definition)["status"] == "disputed"
    with pytest.raises(KeyError, match="baseline"):
        segments_record(store, "baseline", "no such definition")
    with pytest.raises(ValueError, match="not both"):
        publish(store, tracker, "baseline", finding_id="x", definition=definition)


def test_an_imported_run_gives_the_same_record_of_its_report(
    store, tmp_path, example_request, example_result
):
    plan = {"leaderboard": {"name": "units", "enabled": True}}
    store.persist("remote", example_request, example_result, plan=plan)
    other = ResultStore(tmp_path / "other.duckdb", "example")
    other.import_run(
        "remote", example_request, example_result, plan=plan, manifest=store.get_manifest("remote")
    )
    table = segments_table()
    definition = table["definition_digest"].iloc[0]
    for target in (store, other):
        target.save_segment_scores("remote", table)
    assert canonical(segments_record(other, "remote", definition)) == canonical(
        segments_record(store, "remote", definition)
    )


def test_a_report_is_sent_without_details(store, persist, tracker, monkeypatch):
    persist("baseline")
    table = segments_table()
    store.save_segment_scores("baseline", table)
    given = []
    write = tracker.write

    def detailed(record, **details):
        given.append(details)
        write(record)

    monkeypatch.setattr(tracker, "takes_details", True, raising=False)
    monkeypatch.setattr(tracker, "write", detailed)
    definition = table["definition_digest"].iloc[0]
    assert publish(store, tracker, "baseline", definition=definition)["status"] == "confirmed"
    assert given == [{}]


def test_a_report_that_is_not_sent_names_the_run_to_publish(
    store, persist, tracker, monkeypatch, caplog
):
    persist("baseline")
    table = segments_table()
    store.save_segment_scores("baseline", table)

    def offline(record):
        raise ConnectionError("private details")

    monkeypatch.setattr(tracker, "write", offline)
    definition = table["definition_digest"].iloc[0]
    pending = publish(store, tracker, "baseline", definition=definition)
    assert pending["status"] == "pending" and pending_publications(store) == [pending]
    assert caplog.messages[-1].endswith("Retry with: ml publish baseline")

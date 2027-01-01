from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from boards import PAIRS, segments_table

from machine_learning_lib.results import ResultStore
from machine_learning_lib.results._tables import canonical
from machine_learning_lib.tracking import (
    StagedRun,
    db_status,
    findings,
    list_runs,
    lookup_run,
    publish,
    record_finding,
    sync_runs,
)
from machine_learning_lib.tracking.records import segments_id, segments_record


class LocalSource:
    """A verified source and staged payload. Only fetch may touch model bytes."""

    def __init__(self, store, payload):
        self.store = store
        self.payload = payload
        self.fetches = []
        self.scope = []

    def discover(self, *, template, task):
        self.scope.append((template, task))
        return ["missing", "remote", "remote"]

    def manifest(self, run_id):
        return self.store.get_manifest(run_id)

    def fetch(self, run_id):
        self.fetches.append(run_id)
        return self.payload

    def findings(self, run_id):
        return self.store.findings(run_id)


@pytest.fixture
def source(tmp_path, example_request, example_result, sample_archive):
    original = ResultStore(tmp_path / "remote.duckdb", "example")
    request = replace(example_request, backend="sagemaker")
    plan = {
        "leaderboard": {"name": "units", "enabled": True},
        "log_to_leaderboard": False,
    }
    original.persist(
        "remote", request, example_result, plan=plan, archive=sample_archive
    )
    return LocalSource(
        original, StagedRun(request, example_result, plan, sample_archive)
    )


def test_missing_stale_and_late_reports(store, source, tracker, sample_archive):
    assert list_runs(store, run_id="remote") == []
    original = source.store
    publish(original, tracker, "remote")
    (first,) = sync_runs(store, source, run_id="remote", tracker=tracker)
    assert first["status"] == "imported" and first["tracking"]["status"] == "confirmed"
    assert first["sync"]["last_success"] and not first["sync"]["last_error"]
    assert store.get_manifest("remote") == original.get_manifest("remote")
    assert store.read_archive("remote") == sample_archive
    local = lookup_run(store, "remote")
    assert local["backend"] == "sagemaker" and not local["log_to_leaderboard"]
    assert local["report_pending"]
    record_finding(
        original,
        "remote",
        {
            "author": "reviewer",
            "finding_id": "first",
            "evidence": {"metric": "test/units_mae", "tables": ["predictions"]},
        },
    )
    publish(original, tracker, "remote", finding_id="first")
    record_finding(
        original,
        "remote",
        {
            "author": "reviewer",
            "finding_id": "second",
            "supersedes": "first",
        },
    )
    writes = list(tracker.writes)
    # A stale provider observation must not enable the imported opt-out.
    tracker.records["example", "remote"]["log_to_leaderboard"] = True
    (second,) = sync_runs(store, source, run_id="remote", tracker=tracker)
    assert (
        second["status"] == "refreshed" and second["tracking"]["status"] == "disputed"
    )
    # The provider never saw the second report, so the sync sends it.
    assert [r["status"] for r in second["reports"]] == ["confirmed", "confirmed"]
    assert second["sync"]["last_success"] != first["sync"]["last_success"]
    pending = db_status(store)["pending_publications"]
    assert [p["status"] for p in pending] == ["disputed"]
    ((_, review),) = tracker.writes[len(writes) :]
    assert tracker.records["example", review]["finding_id"] == "second"
    assert source.fetches == ["remote"]
    assert not lookup_run(store, "remote")["log_to_leaderboard"]
    assert findings(store, "remote")[0]["superseded"]
    assert findings(store, "remote")[0]["evidence"]["candidate"] == 0.75
    assert len(list_runs(store)) == 1 and db_status(store)["last_sync"]


def test_checksum_failure_does_not_replace_verified_copy(store, source, monkeypatch):
    payload = source.payload
    source.payload = replace(payload, archive=b"bad")
    (failed,) = sync_runs(store, source, run_id="remote")
    assert failed["status"] == "pending" and not failed["sync"]["last_success"]
    assert db_status(store)["pending_imports"][0]["run_id"] == "remote"
    with pytest.raises(KeyError):
        store.get_run("remote")
    source.payload = payload
    (success,) = sync_runs(store, source, run_id="remote")
    assert success["status"] == "imported" and not db_status(store)["pending_imports"]
    changed = {
        **source.manifest("remote"),
        "summary_sha256": "changed",
        "revision": "2",
    }
    with monkeypatch.context() as patch:
        patch.setattr(source, "manifest", lambda _: changed)
        (conflict,) = sync_runs(store, source, run_id="remote")
    assert conflict["status"] == "pending"
    assert conflict["sync"]["last_success"] == success["sync"]["last_success"]
    assert conflict["sync"]["manifest_sha256"] == success["sync"]["manifest_sha256"]
    assert store.read_archive("remote") == payload.archive
    sync_runs(store, source, run_id="remote")
    assert not db_status(store)["pending_imports"]


def test_late_finding_conflict_rolls_back_batch(store, source, monkeypatch):
    initial = {"author": "a", "finding_id": "first"}
    source.store.record_finding("remote", initial)
    (first,) = sync_runs(store, source, run_id="remote")
    reports = [{**initial, "finding_id": "added"}, {**initial, "author": "b"}]
    monkeypatch.setattr(source, "findings", lambda _: reports)
    (failure,) = sync_runs(store, source, run_id="remote")
    assert failure["status"] == "pending"
    assert failure["sync"]["last_success"] == first["sync"]["last_success"]
    assert store.findings("remote") == source.store.findings("remote")
    assert source.fetches == ["remote"]


def test_scope_discovery_and_unavailable_provider(store, source, tracker, monkeypatch):
    with pytest.raises(ValueError):
        sync_runs(store, source)
    with pytest.raises(ValueError):
        sync_runs(store, source, run_id="remote", template="unexpected")
    scoped = sync_runs(store, source, template="example.baseline", task="tune")
    assert all(row["status"] == "pending" for row in scoped)
    assert list_runs(store) == [] and not source.fetches
    assert not list_runs(store) and all(
        row["status"] == "pending"
        for row in sync_runs(store, source, template="different", task="train")
    )

    def offline(*args):
        raise ConnectionError("offline")

    monkeypatch.setattr(tracker, "lookup", offline)
    missing, recovered = sync_runs(
        store, source, template="example.baseline", task="train", tracker=tracker
    )
    assert source.scope[-1] == ("example.baseline", "train")
    assert missing["status"] == "pending" and recovered["status"] == "imported"
    assert recovered["tracking"]["status"] == "pending" and not tracker.writes
    assert [r["run_id"] for r in db_status(store)["pending_imports"]] == ["missing"]


def test_concurrent_sync_shares_one_verified_run(store, source):
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(
            pool.map(lambda _: sync_runs(store, source, run_id="remote"), range(3))
        )
    assert all(rows[0]["status"] in {"imported", "refreshed"} for rows in results)
    assert [r["run_id"] for r in list_runs(store)] == ["remote"]
    assert store.get_manifest("remote") == source.manifest("remote")


def test_sync_sends_a_run_the_provider_never_saw(store, source, tracker):
    (row,) = sync_runs(store, source, run_id="remote", tracker=tracker)
    assert row["tracking"]["status"] == "confirmed"
    (row,) = sync_runs(store, source, run_id="remote", tracker=tracker)
    assert row["tracking"]["status"] == "confirmed"
    assert tracker.writes == [("example", "remote")]


def test_sync_sends_the_report_of_an_imported_run(store, source, tracker):
    (row,) = sync_runs(store, source, run_id="remote", tracker=tracker)
    assert "segments" not in row
    table = segments_table()
    definition = table["definition_digest"].iloc[0]
    for target in (source.store, store):
        target.save_segment_scores("remote", table)
    # The run came through the source, and its report has the same record in both stores.
    assert canonical(segments_record(store, "remote", definition)) == canonical(
        segments_record(source.store, "remote", definition)
    )
    (row,) = sync_runs(store, source, run_id="remote", tracker=tracker)
    assert [r["status"] for r in row["segments"]] == ["confirmed"]
    assert tracker.writes[-1] == ("example", segments_id(store, "remote", definition))
    writes = list(tracker.writes)
    sync_runs(store, source, run_id="remote", tracker=tracker)
    assert tracker.writes == writes


def test_the_first_sync_sends_the_report_of_an_imported_run(
    store, tracker, tmp_path, example_request, example_result, sample_archive
):
    original = ResultStore(tmp_path / "scored.duckdb", "example")
    request = replace(example_request, backend="sagemaker")
    plan = {
        "leaderboard": {"name": "units", "enabled": True},
        "log_to_leaderboard": False,
        "board": {"segments": PAIRS},
    }
    table = segments_table()
    result = replace(example_result, tables={**example_result.tables, "segments": table})
    original.persist("remote", request, result, plan=plan, archive=sample_archive)
    source = LocalSource(original, StagedRun(request, result, plan, sample_archive))
    (row,) = sync_runs(store, source, run_id="remote", tracker=tracker)
    assert row["status"] == "imported"
    assert [r["status"] for r in row["segments"]] == ["confirmed"]
    report = segments_id(store, "remote", table["definition_digest"].iloc[0])
    assert tracker.records["example", report]["source_run_id"] == "remote"

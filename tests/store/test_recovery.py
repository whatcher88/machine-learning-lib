import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256

import duckdb
import pandas as pd
import pytest

from machine_learning_lib.results import ResultStore, _artifacts
from machine_learning_lib.types import TaskResult


def test_concurrent_reservations_in_other_interpreters(tmp_path, example_request):
    path = tmp_path / "shared.duckdb"
    code = """
import json, sys
from pathlib import Path
from pydantic import TypeAdapter
from machine_learning_lib.types import ResolvedRequest
from machine_learning_lib.results import ResultStore, RunInProgress
store = ResultStore(Path(sys.argv[1]), 'example')
request = TypeAdapter(ResolvedRequest).validate_json(sys.stdin.read())
try:
    result = store.reserve(request, {'stage': 1})
except RunInProgress as exc:
    result = (exc.run_id, False)
print(json.dumps(result))
"""

    def submit(_):
        job = subprocess.run(
            [sys.executable, "-I", "-c", code, str(path)],
            input=json.dumps(asdict(example_request), default=str),
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(job.stdout)

    with ThreadPoolExecutor(max_workers=3) as executor:
        attempts = list(executor.map(submit, range(3)))
    assert len({run_id for run_id, _ in attempts}) == 1
    assert sum(acquired for _, acquired in attempts) == 1
    with duckdb.connect(str(path), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 1


def test_interrupted_publication_and_explicit_retry(
    tmp_path,
    example_request,
    example_result,
    sample_archive,
    monkeypatch,
):
    store = ResultStore(tmp_path / "store.db", "example", chunk_size=23)
    plan = {"recipe": "unchanged"}
    run_id, _ = store.reserve(example_request, plan)
    original = _artifacts.write_archive

    def interrupt(*args):
        original(*args)
        raise OSError("interrupted after writing model")

    with monkeypatch.context() as patch:
        patch.setattr(_artifacts, "write_archive", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            store.persist(
                run_id, example_request, example_result, plan=plan, archive=sample_archive
            )
    assert store.get_run(run_id).status == "running"
    assert not store.get_run(run_id).metrics
    assert not store.table_descriptors(run_id)
    assert not store.is_trusted(sha256(sample_archive).hexdigest())
    with duckdb.connect(str(store.path), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM artifact_chunks").fetchone()[0] == 0
    store.persist(run_id, example_request, example_result, plan=plan, archive=sample_archive)
    assert store.read_archive(run_id) == sample_archive

    failed = replace(example_request, request_id="failed")
    retry, _ = store.reserve(failed, plan)
    store.fail(retry, "worker stopped")
    assert store.reserve(failed, plan) == (retry, False)
    assert store.get_run(retry).diagnostics == {"failure": "worker stopped"}
    with pytest.raises(ValueError, match="request"):
        store.reserve(failed, {"recipe": "changed"}, retry_failed=True)
    first = retry
    retry, acquired = store.reserve(failed, plan, retry_failed=True)
    assert acquired and retry != first
    assert store.get_run(first).status == "failed"
    assert store.get_run(first).diagnostics == {"failure": "worker stopped"}
    result = store.persist(retry, failed, example_result, plan=plan)
    assert result.status == "completed"
    assert store.reserve(failed, plan, retry_failed=True) == (retry, False)


def test_staged_sync_atomicity_late_findings_and_idempotence(
    tmp_path,
    example_request,
    example_result,
    sample_archive,
):
    remote = ResultStore(tmp_path / "source.db", "example")
    local = ResultStore(tmp_path / "destination.db", "example")
    request = replace(example_request, backend="sagemaker")
    remote.persist("remote", request, example_result, archive=sample_archive)
    source = remote.get_manifest("remote")
    args = ("remote", request, example_result)
    options = {"manifest": source, "archive": sample_archive}
    broken = {"finding_id": "x", "author": "a", "evidence": {"tables": ["missing"]}}
    with pytest.raises(ValueError, match="Unknown evidence table"):
        local.import_run(*args, **options, findings=[broken])
    with pytest.raises(KeyError):
        local.get_run("remote")
    assert local.sync_state("remote")["last_error"]
    assert not local.sync_state("remote")["last_success"]
    result = local.import_run(*args, **options)
    assert result.backend == "sagemaker"
    assert local.get_manifest("remote") == source
    assert local.read_archive("remote") == sample_archive
    first = {
        "finding_id": "a",
        "author": "me",
        "conclusion": "original",
        "evidence": {"metric": "test/units_mae", "candidate": 123, "tables": ["predictions"]},
    }
    for _ in range(2):
        assert local.import_run(*args, **options, findings=[first]) == result
    assert local.findings("remote")[0]["evidence"]["candidate"] == 0.75
    assert len(local.findings("remote")) == 1
    with pytest.raises(ValueError, match="conflict"):
        local.record_finding("remote", {**first, "conclusion": "changed"})
    updated = {**first, "finding_id": "b", "conclusion": "revised", "supersedes": "a"}
    local.record_finding("remote", updated)
    assert [f["finding_id"] for f in local.findings("remote")] == ["a", "b"]
    receipt = local.sync_state("remote")
    assert receipt["last_success"] and not receipt["last_error"]
    with pytest.raises(ValueError, match="manifest"):
        local.import_run(*args, manifest=source, archive=b"wrong")
    with pytest.raises(ValueError, match="manifest"):
        local.import_run(*args, manifest={**source, "schema_version": 2}, archive=sample_archive)
    assert local.sync_state("remote")["last_success"] == receipt["last_success"]
    assert local.get_run("remote") == result
    assert local.read_archive("remote") == sample_archive
    assert local.import_run(*args, **options) == result
    assert not local.sync_state("remote")["last_error"]


def test_indexed_nullable_data_and_missing_table(tmp_path, example_request):
    store = ResultStore(tmp_path / "store.db", "example")
    frame = pd.DataFrame(
        {
            "numeric": pd.array([3, None], dtype="Int64"),
            "value": [1.0, float("nan")],
            "level": pd.Categorical(["a", "b"], categories=["a", "b", "c"], ordered=True),
        },
        index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["id", "position"]),
    )
    result = TaskResult({"test/loss": 0.123}, {"segments": frame})
    store.persist("train", example_request, result)
    pd.testing.assert_frame_equal(store.get_run("train").table("segments"), frame)
    with duckdb.connect(str(store.path)) as db:
        relation = db.execute("SELECT relation_name FROM task_tables").fetchone()[0]
        db.execute(f"DELETE FROM outputs.{relation} WHERE _row_no=0")
    with pytest.raises(ValueError, match="Corrupt result table"):
        store.get_run("train").table("segments")


def test_nested_diagnostics_exact_values(tmp_path, example_request):
    from decimal import Decimal

    store = ResultStore(tmp_path / "store.db", "example")
    frame = pd.DataFrame(
        {
            "labels": [["A", "B"], ["B", "C"]],
            "scores": [{"one": 0.1, "two": 0.2}, {"one": 0.3}],
            "mixed": ["1", 1],
            "units": [Decimal("9007199254740993.12345"), None],
        }
    )
    model = store.persist("fold", example_request, TaskResult({}, {"folds": frame}))
    pd.testing.assert_frame_equal(model.table("folds"), frame)


def test_missing_and_foreign_database_reads(tmp_path):
    path = tmp_path / "other.db"
    store = ResultStore(path, "example")
    with pytest.raises(FileNotFoundError):
        store.get_run("unknown")
    assert not path.exists()
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE other(i INTEGER)")
    with pytest.raises(ValueError, match="project"):
        store.get_run("unknown")


def test_read_v1_then_migrate_on_retry(tmp_path, example_request):
    from machine_learning_lib.results._database import _MIGRATIONS
    from machine_learning_lib.results._store import _request

    store = ResultStore(tmp_path / "v1.duckdb", "example")
    plan, body_hash = _request(example_request, {"stage": 1})
    with duckdb.connect(str(store.path)) as db:
        db.execute(_MIGRATIONS[0])
        db.execute("INSERT INTO store_info VALUES ('example', 1)")
        db.execute(
            """INSERT INTO runs (
                run_id, request_id, request_hash, project_name, template, task,
                profile, backend, status, plan, failure
            ) VALUES ('previous', ?, ?, 'example', ?, 'train', 'local', 'local',
                      'failed', ?, 'interrupted')""",
            [example_request.request_id, body_hash, example_request.model_name, json.dumps(plan)],
        )
    assert store.get_run("previous").diagnostics == {"failure": "interrupted"}
    experiment = store.get_run("previous").experiment_id
    assert experiment
    with store._connection() as db:
        assert db.execute("SELECT version FROM store_info").fetchone() == (1,)
    retry_id, acquired = store.reserve(example_request, plan, retry_failed=True)
    assert acquired and retry_id != "previous"
    with store._connection() as db:
        assert db.execute("SELECT version FROM store_info").fetchone() == (3,)
        assert db.execute("SELECT DISTINCT experiment_id FROM runs").fetchall() == [(experiment,)]
        assert db.execute("SELECT experiment_id FROM experiments").fetchall() == [(experiment,)]
        assert db.execute(
            "SELECT run_id, status, attempt, retry_of FROM runs ORDER BY attempt"
        ).fetchall() == [
            ("previous", "failed", 1, None),
            (retry_id, "running", 2, "previous"),
        ]

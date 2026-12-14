import subprocess
import sys
from dataclasses import replace
from hashlib import sha256

import duckdb
import pandas as pd
import pytest

from machine_learning_lib.results import ResultStore, RunInProgress
from machine_learning_lib.types import TaskResult


@pytest.fixture
def store(tmp_path):
    return ResultStore(tmp_path / ".ml/results.duckdb", "example", chunk_size=17)


def test_archive_round_trip_across_processes(
    store, example_request, example_result, sample_archive, tmp_path
):
    assert not store.path.exists()
    saved = store.persist("train-1", example_request, example_result, archive=sample_archive)
    assert saved.model_uri == "duckdb://results/train-1/model"
    assert saved.artifacts["model"].size_bytes == len(sample_archive)
    assert saved.artifacts["model"].sha256 == store.trusted_digest("train-1")
    assert store.is_trusted(sha256(sample_archive).hexdigest())
    assert not store.is_trusted("a" * 64)
    assert not list(store.path.parent.glob("*.tar.gz"))
    with duckdb.connect(str(store.path), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM artifact_chunks").fetchone()[0] > 1
        assert (
            db.execute("SELECT count(*) FROM predictions WHERE run_id = 'train-1'").fetchone()[0]
            == 4
        )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
from pathlib import Path
import sys
from machine_learning_lib.results import ResultStore
store = ResultStore(Path(sys.argv[1]), "example")
run = store.get_run("train-1")
assert run.metrics["test/units_mae"] == 0.75
assert run.table("predictions").index.tolist() == ["r11", "r12", "r13", "r14"]
store.export_model("train-1", Path("offline.tar.gz"))
""",
            str(store.path),
        ],
        cwd=tmp_path,
        check=True,
    )
    path = tmp_path / "offline.tar.gz"
    assert path.read_bytes() == sample_archive
    with pytest.raises(FileExistsError):
        store.export_model("train-1", path)
    with pytest.raises(KeyError):
        saved.table("other")
    with pytest.raises(ValueError, match="project"):
        ResultStore(store.path, "other").read_archive("train-1")


def test_request_reservation_and_retry(store, example_request, example_result, sample_archive):
    plan = {"request_id": example_request.request_id, "fingerprints": {"scoring": "scores"}}
    run_id, acquired = store.reserve(example_request, plan)
    assert acquired and store.get_run(run_id).status == "running"
    with pytest.raises(RunInProgress) as exc:
        store.reserve(example_request, plan)
    assert exc.value.run_id == run_id
    with pytest.raises(ValueError, match="request"):
        store.reserve(example_request, {**plan, "change": True})
    saved = store.persist(
        run_id, example_request, example_result, archive=sample_archive, plan=plan
    )
    assert store.get_plan(run_id) == plan
    assert store.reserve(example_request, plan) == (run_id, False)
    assert (
        store.persist(run_id, example_request, example_result, archive=sample_archive, plan=plan)
        == saved
    )
    with pytest.raises(ValueError, match="conflict"):
        store.persist(run_id, example_request, example_result, archive=b"changed", plan=plan)
    second = replace(example_request, request_id="second")
    store.persist("train-2", second, example_result, archive=sample_archive)
    with duckdb.connect(str(store.path), read_only=True) as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 2
        assert db.execute("SELECT count(*) FROM predictions").fetchone()[0] == 8
        assert (
            db.execute("SELECT count(*) FROM artifact_chunks").fetchone()[0]
            == (len(sample_archive) + 16) // 17
        )


@pytest.mark.parametrize(
    "corruption",
    [
        "DELETE FROM artifact_chunks WHERE chunk_no=1",
        "UPDATE artifact_chunks SET payload='bad'::BLOB WHERE chunk_no=1",
        "UPDATE artifacts SET size_bytes=100000 WHERE output_key='model'",
    ],
)
def test_corruption_checked_on_materialization_only(
    store, example_request, example_result, sample_archive, corruption
):
    store.persist("train", example_request, example_result, archive=sample_archive)
    with duckdb.connect(str(store.path)) as db:
        db.execute(corruption)
    assert store.get_run("train").metrics == example_result.metrics
    with pytest.raises(ValueError, match="archive"):
        store.read_archive("train")
    path = store.path.parent / "bad.tar.gz"
    with pytest.raises(ValueError, match="archive"):
        store.export_model("train", path)
    assert not path.exists()


def test_report_only_run_and_schema_evolution(store, example_request, example_result, tmp_path):
    result = replace(
        example_result, diagnostics={"history": {"status": "unavailable"}}, selected_point="point-4"
    )
    saved = store.persist("eval", replace(example_request, task="evaluate"), result)
    assert saved.model_uri is None
    assert saved.diagnostics == result.diagnostics
    assert saved.selected_point == "point-4"
    with pytest.raises(KeyError):
        store.read_archive("eval")
    schema = store.table_descriptors("eval")["predictions"]
    assert schema["schema_version"] == 1
    assert schema["row_count"] == 4
    pd.testing.assert_frame_equal(saved.table("predictions"), result.tables["predictions"])
    fresh = pd.DataFrame({"other": [1, 2], "value": [3.5, 1.5]})
    store.persist(
        "new",
        replace(example_request, request_id="new"),
        TaskResult({"test/score": 0.12345678912345678}, {"predictions": fresh}),
    )
    run = store.get_run("new")
    assert run.metrics["test/score"] == 0.12345678912345678
    pd.testing.assert_frame_equal(run.table("predictions"), fresh)
    pd.testing.assert_frame_equal(saved.table("predictions"), result.tables["predictions"])
    csv_path = store.export_table("new", "predictions", tmp_path / "p.csv")
    pd.testing.assert_frame_equal(pd.read_csv(csv_path), fresh)
    parquet = store.export_table("new", "predictions", tmp_path / "p.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(parquet), fresh)

from dataclasses import dataclass
from hashlib import sha256

import pytest

from machine_learning_lib.contracts import ResultStore
from machine_learning_lib.types import (
    Artifact,
    ModelReader,
    ModelWriter,
    ResolvedRequest,
    RunResult,
    TaskResult,
    VerifiedArchive,
)


@dataclass
class FakeArchive:
    data: bytes
    sha256: str
    manifest: dict
    reader: ModelReader

    def read_bytes(self, name: str) -> bytes:
        return self.reader.read_bytes(name)


def test_model_state_round_trip(memory_files):
    writer: ModelWriter = memory_files
    writer.write_bytes("state.bin", b"\x00fixture\xff")
    # A stand-in for Bundle's verified view, independent of the storage sample.
    data = b"fake container"
    archive: VerifiedArchive = FakeArchive(
        data, sha256(data).hexdigest(), {"schema_version": 1}, memory_files,
    )
    reader: ModelReader = archive
    assert reader.read_bytes("state.bin") == b"\x00fixture\xff"
    assert archive.manifest["schema_version"] == 1
    assert archive.sha256 == sha256(archive.data).hexdigest()
    with pytest.raises(KeyError):
        reader.read_bytes("missing")


class MemoryStore:
    def __init__(self):
        self.runs = {}
        self.archives = {}

    def persist(
        self, run_id: str, request: ResolvedRequest, result: TaskResult, *,
        archive: bytes | None = None,
    ) -> RunResult:
        artifacts = {}
        uri = None
        if archive is not None:
            self.archives[run_id] = archive
            artifacts["model"] = Artifact("tar.gz", sha256(archive).hexdigest(), len(archive))
            uri = f"memory://{run_id}/model"
        run = RunResult(
            run_id=run_id, request_id=request.request_id, project_name=request.project_name,
            experiment_id=f"exp-{request.request_id}",
            template=request.model_name, task=request.task, profile=request.profile,
            backend=request.backend, status="completed", metrics=result.metrics,
            artifacts=artifacts, model_uri=uri, selected_point=result.selected_point,
            table=result.tables.__getitem__,
        )
        self.runs[run_id] = run
        return run

    def get_run(self, run_id: str) -> RunResult:
        return self.runs[run_id]

    def read_archive(self, run_id: str) -> bytes:
        return self.archives[run_id]


def test_persist_and_read(example_request, example_result, sample_archive):
    store: ResultStore = MemoryStore()
    saved = store.persist("run-001", example_request, example_result, archive=sample_archive)
    run = store.get_run(saved.run_id)
    assert run.request_id == example_request.request_id
    assert run.metrics == {"test/units_mae": 0.75}
    assert run.table("predictions").equals(example_result.tables["predictions"])
    with pytest.raises(KeyError):
        run.table("missing")
    assert run.model_uri == "memory://run-001/model"
    assert run.artifacts["model"].sha256 == sha256(sample_archive).hexdigest()
    assert store.read_archive(run.run_id) == sample_archive

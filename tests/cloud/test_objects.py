"""Exercise object integrity, publication order and the real local sync transaction."""

import json
from dataclasses import asdict, replace
from hashlib import sha256

import pytest

import machine_learning_lib as ml
from machine_learning_lib.backends.cloud.request import TrainingRequest
from machine_learning_lib.results import ResultStore
from machine_learning_lib.results._tables import canonical


@pytest.fixture
def staged(objects, tmp_path, example_request, example_result, sample_archive):
    from machine_learning_lib.backends.cloud.objects import stage

    request = replace(example_request, backend="sagemaker", profile="remote")
    snapshot = request.dataset.uri.read_bytes()
    plan = json.loads(canonical(asdict(request)))
    plan.update(
        snapshot=sha256(snapshot).hexdigest(),
        package_digest="f" * 64,
        runtime_digest="d" * 64,
        cloud={
            "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/example@sha256:" + "a" * 64
        },
    )
    job = TrainingRequest.from_plan(plan, run_id="train-1", attempt=1)
    inputs = stage(objects, job, plan, snapshot)
    worker = ResultStore(tmp_path / "worker.db", request.project_name)
    worker.persist(job.run_id, request, example_result, plan=plan, archive=sample_archive)
    return inputs, worker


def test_stage_is_immutable_and_verified_before_use(staged, objects):
    from machine_learning_lib.backends.cloud.objects import read_inputs, stage

    inputs, worker = staged
    request = inputs.request
    assert objects.written[-1] == request.prefix + "request.json"
    plan, snapshot = read_inputs(objects, inputs)
    assert plan == worker.get_plan(request.run_id)
    assert sha256(snapshot).hexdigest() == request.input_sha256
    assert stage(objects, request, plan, snapshot) == inputs
    with pytest.raises(ValueError, match="snapshot"):
        stage(objects, request, plan, b"changed")
    key = request.prefix + "input.parquet"
    revision, data = objects.data[key]
    objects.data[key] = revision, data[:-1] + b"x"
    with pytest.raises(ValueError, match="checksum"):
        read_inputs(objects, inputs)


def test_completion_last_then_metadata_only_sync(staged, objects, example_project, sample_archive):
    from machine_learning_lib.backends.cloud.outputs import CloudSource, publish_outputs

    inputs, worker = staged
    job = inputs.request
    source = CloudSource(objects, project_name="example")
    objects.interrupt = "model.tar.gz"
    with pytest.raises(OSError, match="interrupted"):
        publish_outputs(objects, inputs, worker)
    assert not list(source.discover(template="example.baseline", task="train"))
    assert job.prefix + "manifest.json" not in objects.data
    objects.interrupt = None
    receipt = publish_outputs(objects, inputs, worker)
    assert objects.written[-1] == job.prefix + "manifest.json"
    writes = len(objects.written)
    assert publish_outputs(objects, inputs, worker) == receipt
    assert len(objects.written) == writes
    assert not list(source.discover(template="other", task=None))
    assert not list(source.discover(template="example.baseline", task="evaluate"))
    copied = ml.sync(project=example_project, source=source, template="example.baseline")
    assert [row["status"] for row in copied] == ["imported"], copied
    store = ml.project(example_project)
    assert store.get_run(job.run_id).backend == "sagemaker"
    assert (
        store.get_run(job.run_id)
        .table("predictions")
        .equals(worker.read_table(job.run_id, "predictions"))
    )
    assert ResultStore(store.results_path, "example").read_archive(job.run_id) == sample_archive
    objects.reads.clear()
    again = ml.sync(project=store, source=source, run_id=job.run_id)
    assert again[0]["status"] == "refreshed"
    assert all(key.endswith(".json") for key, _ in objects.reads)
    assert len(ml.list_runs(project=store)) == 1


@pytest.mark.parametrize("fault", ["size", "checksum", "revision", "rows", "wrong_run", "missing"])
def test_invalid_output_is_never_visible(staged, objects, example_project, fault):
    from machine_learning_lib.backends.cloud.outputs import CloudSource, publish_outputs

    inputs, worker = staged
    job = inputs.request
    publish_outputs(objects, inputs, worker)
    key = job.prefix + "manifest.json"
    revision, text = objects.data[key]
    manifest = json.loads(text)
    table = manifest["tables"][0]["object"]
    if fault == "rows":
        manifest["tables"][0]["rows"] += 1
    elif fault == "wrong_run":
        manifest["inputs"]["request"]["run_id"] = "other"
    elif fault == "missing":
        manifest["tables"] = []
    elif fault == "size":
        table["size_bytes"] += 1
    elif fault == "checksum":
        table["sha256"] = "0" * 64
    else:
        table["revision"] = "old"
    objects.data[key] = revision, json.dumps(manifest).encode()
    source = CloudSource(objects, project_name="example")
    result = ml.sync(project=example_project, source=source, run_id=job.run_id)
    assert result[0]["status"] == "pending"
    assert not ml.list_runs(project=example_project)
    assert ml.db_status(project=example_project)["pending_imports"]


def test_worker_transport_preserves_range_and_explicit_integer_indexes(tmp_path):
    import pandas as pd

    from machine_learning_lib.backends.exchange import read_result, write_result
    from machine_learning_lib.results._tables import Table
    from machine_learning_lib.types import TaskResult

    tables = {
        "range": pd.DataFrame({"a": [1, 2]}, index=pd.RangeIndex(3, 7, 2, name="row")),
        "keys": pd.DataFrame({"a": [1, 2]}, index=pd.Index([3, 5], name="id")),
    }
    write_result(tmp_path, TaskResult({}, tables))
    restored = read_result(tmp_path)
    for name, original in tables.items():
        loaded = restored.tables[name]
        assert Table.prepare(original).sha256 == Table.prepare(loaded).sha256
        pd.testing.assert_index_equal(loaded.index, original.index, exact=True)


def test_discovery_isolates_damaged_completions(staged, objects, example_project):
    from machine_learning_lib.backends.cloud.objects import stage
    from machine_learning_lib.backends.cloud.outputs import CloudSource, publish_outputs

    inputs, worker = staged
    publish_outputs(objects, inputs, worker)
    plan = worker.get_plan(inputs.request.run_id)
    data = objects.data[inputs.request.prefix + "input.parquet"][1]
    for key, template in [("damaged", "example.baseline"), ("unrelated", "other")]:
        updated = {**plan, "request_id": key, "model_name": template}
        job = TrainingRequest.from_plan(updated, run_id=key, attempt=1)
        stage(objects, job, updated, data)
        objects.put(job.prefix + "manifest.json", b"{")
    source = CloudSource(objects, project_name="example")
    rows = ml.sync(
        project=example_project, source=source, template="example.baseline", task="train"
    )
    assert {r["run_id"]: r["status"] for r in rows} == {
        "train-1": "imported",
        "damaged": "pending",
    }
    assert ml.db_status(project=example_project)["pending_imports"]
    assert [row["run_id"] for row in ml.list_runs(project=example_project)] == ["train-1"]


@pytest.mark.parametrize("has_history", [False, True])
def test_worker_and_sync_keep_retry_lineage(
    staged,
    objects,
    example_project,
    example_request,
    example_result,
    sample_archive,
    tmp_path,
    has_history,
):
    from machine_learning_lib.backends.cloud.objects import stage
    from machine_learning_lib.backends.cloud.outputs import CloudSource, publish_outputs

    first, original = staged
    request = replace(example_request, backend="sagemaker", profile="remote")
    plan = original.get_plan(first.request.run_id)
    worker = ResultStore(tmp_path / "next.duckdb", "example")
    target = ResultStore(ml.project(example_project).results_path, "example")
    if has_history:
        for db in (worker, target):
            db.reserve(request, plan, assigned=first.request.assignment)
            db.fail(first.request.run_id, "interrupted")
    job = TrainingRequest.from_plan(
        plan, run_id="train-2", attempt=2, retry_of=first.request.run_id
    )
    data = request.dataset.uri.read_bytes()
    inputs = stage(objects, job, plan, data)
    if has_history:
        wrong = TrainingRequest.from_plan(plan, run_id="train-2", attempt=2, retry_of="different")
        with pytest.raises(ValueError, match="attempt"):
            worker.reserve(request, plan, assigned=wrong.assignment)
    assert worker.reserve(request, plan, assigned=job.assignment) == (job.run_id, True)
    worker.persist(job.run_id, request, example_result, plan=plan, archive=sample_archive)
    assert worker.reserve(request, plan, assigned=job.assignment) == (job.run_id, False)
    publish_outputs(objects, inputs, worker)
    source = CloudSource(objects, project_name="example")
    for expected in ("imported", "refreshed"):
        rows = ml.sync(project=example_project, source=source, run_id=job.run_id)
        assert rows[0]["status"] == expected, rows
    for db in (worker, target):
        receipt = db.get_manifest(job.run_id)
        assert (receipt["attempt"], receipt["retry_of"]) == (2, first.request.run_id)

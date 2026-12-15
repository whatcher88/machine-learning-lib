"""Reuse the shared staging fixture, training rehearsal and real sync transaction."""

import json

import pytest
from fake_s3 import ServiceError
from test_worker import (
    test_offline_parity_and_recovery_on_another_machine as test_s3_worker_parity,  # noqa: F401
)

import machine_learning_lib as ml
from machine_learning_lib.backends.cloud.objects import read_inputs, stage
from machine_learning_lib.backends.cloud.outputs import CloudSource, publish_outputs
from machine_learning_lib.backends.cloud.request import TrainingRequest
from machine_learning_lib.results import ResultStore

BUCKET = "example-ml"
ROOT = "tenant/runs/"


def test_interrupted_publication_and_lost_acknowledgement(
    staged, objects, client, monkeypatch, example_project, sample_archive
):
    inputs, worker = staged
    job = inputs.request
    source = CloudSource(objects, project_name="example")
    plan, snapshot = read_inputs(objects, inputs)
    assert stage(objects, job, plan, snapshot) == inputs
    create = client.put_object

    def interrupted(**kwargs):
        if kwargs["Key"].endswith("model.tar.gz"):
            raise ServiceError(503, "SlowDown")
        return create(**kwargs)

    monkeypatch.setattr(client, "put_object", interrupted)
    with pytest.raises(ServiceError, match="SlowDown"):
        publish_outputs(objects, inputs, worker)
    assert source.discover(template="example.baseline", task=None) == []
    assert (BUCKET, ROOT + job.prefix + "manifest.json") not in client.versions
    assert (
        ml.sync(project=example_project, source=source, run_id=job.run_id)[0]["status"] == "pending"
    )

    def lost_ack(**kwargs):
        result = create(**kwargs)
        if kwargs["Key"].endswith("manifest.json"):
            raise TimeoutError("lost acknowledgement")
        return result

    monkeypatch.setattr(client, "put_object", lost_ack)
    with pytest.raises(TimeoutError, match="lost acknowledgement"):
        publish_outputs(objects, inputs, worker)
    monkeypatch.setattr(client, "put_object", create)
    publish_outputs(objects, inputs, worker)
    assert all(len(versions) == 1 for versions in client.versions.values())

    # Simulate an out-of-band replacement. Consumers must read the original pin.
    client.seed(BUCKET, ROOT + job.prefix + "model.tar.gz", b"replacement")
    (row,) = ml.sync(project=example_project, source=source, run_id=job.run_id)
    assert row["status"] == "imported"
    assert not ml.db_status(project=example_project)["pending_imports"]
    store = ResultStore(ml.project(example_project).results_path, "example")
    assert store.read_archive(job.run_id) == sample_archive


def test_scoped_discovery_recovers_around_damaged_completions(
    staged, objects, client, example_project
):
    inputs, worker = staged
    publish_outputs(objects, inputs, worker)
    plan, snapshot = read_inputs(objects, inputs)
    for name, model in [("broken", "example.baseline"), ("unrelated", "other")]:
        updated = {**plan, "request_id": name, "model_name": model}
        job = TrainingRequest.from_plan(updated, run_id=name, attempt=1)
        stage(objects, job, updated, snapshot)
        objects.put(job.prefix + "manifest.json", b"{")
    objects.put("projects/example/runs/unresolved/manifest.json", b"{")
    for bucket, prefix in [
        ("another-ml", ROOT + "projects/example/"),
        (BUCKET, "tenant/runs-2/projects/example/"),
        (BUCKET, ROOT + "projects/example-2/"),
    ]:
        client.seed(bucket, prefix + "runs/outside/manifest.json", b"{")
    client.calls.clear()
    source = CloudSource(objects, project_name="example")
    assert source.discover(template="example.baseline", task="tune") == ["unresolved"]
    rows = ml.sync(
        project=example_project, source=source, template="example.baseline", task="train"
    )
    assert {r["run_id"]: r["status"] for r in rows} == {
        "broken": "pending",
        "unresolved": "pending",
        "train-1": "imported",
    }
    assert all(
        bucket == BUCKET and key.startswith(ROOT + source.root)
        for _, bucket, key, _ in client.calls
    )
    assert [r["run_id"] for r in ml.list_runs(project=example_project)] == ["train-1"]


@pytest.mark.parametrize("fault", ["missing", "corrupt", "denied"])
def test_failed_payload_is_pending_and_a_retry_can_import(
    staged, objects, client, example_project, fault, monkeypatch
):
    inputs, worker = staged
    job = inputs.request
    receipt = publish_outputs(objects, inputs, worker)
    key = ROOT + job.prefix + "table-0.parquet"
    versions = client.versions[BUCKET, key]
    version = receipt.tables[0].object.revision
    get = client.get_object

    def denied(**kwargs):
        if kwargs["Key"] == key:
            raise ServiceError(403, "AccessDenied")
        return get(**kwargs)

    source = CloudSource(objects, project_name="example")
    with monkeypatch.context() as patch:
        if fault == "missing":
            patch.delitem(versions, version)
        elif fault == "corrupt":
            patch.setitem(versions, version, b"x" * len(versions[version]))
        else:
            patch.setattr(client, "get_object", denied)
        (failed,) = ml.sync(project=example_project, source=source, run_id=job.run_id)
        assert failed["status"] == "pending" and not failed["sync"]["last_success"]
        assert not ml.list_runs(project=example_project)
    (recovered,) = ml.sync(project=example_project, source=source, run_id=job.run_id)
    assert recovered["status"] == "imported"
    damaged = json.loads(receipt.model_dump_json())
    damaged["tables"][0]["object"]["sha256"] = "0" * 64
    client.seed(BUCKET, ROOT + job.prefix + "manifest.json", json.dumps(damaged).encode())
    (failed,) = ml.sync(project=example_project, source=source, run_id=job.run_id)
    assert failed["status"] == "pending"
    assert failed["sync"]["last_success"] == recovered["sync"]["last_success"]
    assert (
        ml.get_run(job.run_id, project=example_project)
        .table("predictions")
        .equals(worker.read_table(job.run_id, "predictions"))
    )

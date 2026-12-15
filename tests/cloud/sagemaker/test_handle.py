"""Reattach with only staged objects and service state, even after a lost response."""

import json
import subprocess
import sys
from base64 import b64encode
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from machine_learning_lib.backends.cloud.outputs import publish_outputs
from machine_learning_lib.backends.cloud.sagemaker import SageMakerBackend
from machine_learning_lib.results import ResultStore


class Clock:
    def __init__(self):
        self.elapsed = 0
        self.delays = []

    def monotonic(self):
        return self.elapsed

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.elapsed += seconds


def test_wait_deadline_leaves_attempt_running(prepare, submit, service):
    clock = Clock()
    handle = submit(prepare(), clock=clock)
    for timeout, interval in [(-1, 1), (float("nan"), 1), (1, 0), (1, float("inf"))]:
        with pytest.raises(ValueError):
            handle.wait(timeout=timeout, poll_interval=interval)
    with pytest.raises(TimeoutError):
        handle.wait(timeout=2.5, poll_interval=1)
    assert clock.delays == [1, 1, 0.5]
    assert not service.stops
    assert handle.status().status == "InProgress"


def test_failed_attempt_retry_and_cancellation(prepare, submit, objects, service):
    handle = submit(prepare())
    job = service.jobs[handle.job_name]
    job.update(
        TrainingJobStatus="Failed",
        FailureReason="container exit 1",
        SecondaryStatus="Failed",
        TrainingEndTime=datetime(2026, 1, 5, tzinfo=UTC),
    )
    failure = handle.wait(timeout=0)
    assert failure.status == "Failed"
    assert failure.failure_reason == "container exit 1"
    assert failure.ended_at == "2026-01-05T00:00:00+00:00"
    assert handle.cancel() == failure
    assert not service.stops
    assert submit(prepare()).status() == failure
    second = prepare("run-2", attempt=2, retry_of="run-1")
    retry = submit(second)
    assert retry.job_name != handle.job_name
    assert retry.retry_of == handle.run_id and retry.attempt == 2
    service.drop = True
    assert retry.cancel().status == "Stopping"
    assert retry.cancel().status == "Stopping"
    service.jobs[retry.job_name].update(TrainingJobStatus="Stopped", SecondaryStatus="Stopped")
    cancelled = retry.wait()
    assert cancelled.status == "Stopped"
    assert cancelled.attempt == 2 and cancelled.retry_of == "run-1"
    assert retry.completion() is None
    assert service.stops == [retry.job_name]
    service.jobs.clear()
    backend = SageMakerBackend(service, objects)
    assert backend.resume("example", "run-1").wait() == failure
    assert backend.resume("example", "run-2").cancel() == cancelled
    assert len(service.creates) == 2 and len(service.stops) == 1


def test_pending_then_verified_manifest(
    prepare, submit, service, objects, tmp_path, example_request, example_result, sample_archive
):
    inputs = prepare()
    handle = submit(inputs)
    service.jobs[handle.job_name]["TrainingJobStatus"] = "Completed"
    assert handle.wait().status == "Completed"
    assert handle.completion() is None
    worker = ResultStore(tmp_path / "only-worker.duckdb", "example")
    request = replace(
        example_request, backend="sagemaker", profile="remote", request_id=inputs.request.request_id
    )
    worker.persist(
        handle.run_id,
        request,
        example_result,
        plan=inputs.read_plan(objects),
        archive=sample_archive,
    )
    manifest = publish_outputs(objects, inputs, worker)
    assert handle.completion() == manifest
    key = inputs.request.prefix + "manifest.json"
    revision, data = objects.data[key]
    altered = json.loads(data)
    altered["inputs"]["snapshot"]["revision"] = "changed"
    objects.data[key] = revision, json.dumps(altered).encode()
    with pytest.raises(ValueError):
        handle.completion()


def test_log_pages_include_only_this_job(prepare, submit):
    class Logs:
        def filter_log_events(self, **kwargs):
            assert kwargs["logGroupName"] == "/aws/sagemaker/TrainingJobs"
            assert kwargs["logStreamNamePrefix"] == handle.job_name + "/"
            assert kwargs["startTime"] == 42
            if "nextToken" not in kwargs:
                return {"events": [], "nextToken": "next"}
            assert kwargs["nextToken"] == "next"
            return {"events": [{"message": "loss=0.25", "timestamp": 43}]}

    handle = submit(prepare(), logs_client=Logs())
    assert list(handle.logs(start_time=42)) == [{"message": "loss=0.25", "timestamp": 43}]


def test_resume_never_dispatches_or_uses_another_runs_records(prepare, objects, service, submit):
    inputs = prepare()
    backend = SageMakerBackend(service, objects)
    with pytest.raises(LookupError):
        backend.resume("example", "run-1")
    assert not service.creates
    submit(inputs)
    other = prepare("other", request_id="other")
    suffix = "sagemaker/job.json"
    objects.data[other.request.prefix + suffix] = objects.data[inputs.request.prefix + suffix]
    with pytest.raises(ValueError):
        backend.resume("example", "other")
    with pytest.raises(ValueError):
        backend.resume("example", "../other")


RESTART = r"""
import json
from base64 import b64decode
from pathlib import Path
from machine_learning_lib.backends.cloud.sagemaker import SageMakerBackend

class Remote:
    def __init__(self):
        encoded = json.loads(Path("objects.json").read_bytes())
        self.data = {k: (v, b64decode(b)) for k, (v, b) in encoded.items()}

    def get(self, key, revision=None):
        version, data = self.data[key]
        assert revision in (None, version)
        return data

    def put(self, key, data):
        version, previous = self.data.setdefault(key, ("new", data))
        assert data == previous
        return version

    def keys(self, prefix):
        return [k for k in self.data if k.startswith(prefix)]

class Service:
    def describe_training_job(self, *, TrainingJobName):
        return json.loads(Path("service.json").read_bytes())[TrainingJobName]

store = Remote()
backend = SageMakerBackend(Service(), store)
job = backend.resume("example", "run-2")
assert job.attempt == 2 and job.retry_of == "run-1"
status = job.wait(timeout=0)
assert status.status == "Failed"
assert status.provider_job_id == job.provider_job_id
assert backend.resume("example", "run-2").status() == status
print(status.model_dump_json())
"""


@pytest.mark.parametrize("interrupted", [True, False])
def test_reopen_in_an_isolated_interpreter(
    prepare, submit, objects, service, tmp_path, interrupted
):
    inputs = prepare("run-2", attempt=2, retry_of="run-1")
    if interrupted:
        objects.interrupt = "sagemaker/job.json"
        with pytest.raises(OSError, match="interrupted"):
            submit(inputs)
    else:
        submit(inputs)
    job = service.jobs[inputs.request.job_name]
    job.update(TrainingJobStatus="Failed", FailureReason="synthetic failure")
    (tmp_path / "service.json").write_text(json.dumps(service.jobs))
    encoded = {k: (v, b64encode(data).decode()) for k, (v, data) in objects.data.items()}
    (tmp_path / "objects.json").write_text(json.dumps(encoded))
    child = subprocess.run(
        [sys.executable, "-I", "-W", "error", "-c", RESTART],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    result = json.loads(child.stdout)
    assert result["provider_job_id"] == job["TrainingJobArn"]
    assert result["run_id"] == "run-2" and result["job_name"] == inputs.request.job_name
    assert result["failure_reason"] == "synthetic failure"


def test_wait_handles_late_visibility_of_recorded_job(prepare, submit, service):
    class VisibilityClock(Clock):
        def sleep(self, seconds):
            super().sleep(seconds)
            service.visible = True
            service.jobs[handle.job_name]["TrainingJobStatus"] = "Completed"

    clock = VisibilityClock()
    handle = submit(prepare(), clock=clock)
    service.visible = False
    assert handle.wait(timeout=5, poll_interval=1).status == "Completed"
    assert clock.delays == [1] and service.creates == [handle.job_name]


def test_terminal_record_cannot_be_reassigned(prepare, submit, service, objects):
    inputs = prepare()
    handle = submit(inputs)
    service.jobs[handle.job_name]["TrainingJobStatus"] = "Failed"
    handle.wait()
    key = inputs.request.prefix + "sagemaker/terminal.json"
    revision, data = objects.data[key]
    objects.data[key] = revision, json.dumps(dict(json.loads(data), run_id="changed")).encode()
    with pytest.raises(ValueError, match="terminal"):
        handle.status()

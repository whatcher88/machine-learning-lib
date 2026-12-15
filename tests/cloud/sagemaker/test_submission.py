"""Provider dispatch and replay use the pinned request and validated compute profile."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, RLock

import pytest

import machine_learning_lib as ml
from machine_learning_lib.backends.cloud.objects import read_inputs, stage
from machine_learning_lib.backends.cloud.request import TrainingRequest
from machine_learning_lib.backends.cloud.sagemaker import (
    ConcurrencyLimit,
    SageMakerBackend,
    launcher_inputs,
)


def test_real_yaml_to_container(cloud, profile, objects, service, submit, monkeypatch):
    root, _, receipt = cloud
    plan = ml.validate("example.baseline", project=root, profile="remote", request_id="secret-id")
    job = TrainingRequest.from_plan(plan, run_id="train", attempt=1)
    data = (root / "data/rows.parquet").read_bytes()
    inputs = stage(objects, job, plan, data)
    monkeypatch.setenv("WANDB_API_KEY", "never-forward")
    handle = submit(inputs)
    body = service.jobs[job.job_name]
    assert body["RoleArn"] == profile.role_arn
    assert body["AlgorithmSpecification"]["TrainingImage"] == receipt["image_uri"]
    assert body["ResourceConfig"] == {
        "InstanceType": "ml.m5.large",
        "InstanceCount": 1,
        "VolumeSizeInGB": 30,
    }
    assert body["StoppingCondition"] == {"MaxRuntimeInSeconds": 300}
    uri = profile.s3_prefix + "/" + job.prefix
    assert body["OutputDataConfig"]["S3OutputPath"] == uri + "sagemaker/"
    env = body["Environment"]
    assert "never-forward" not in str(body) and "secret-id" not in str(body)
    assert str(root) not in str(body)
    assert env["ML_REQUEST_URI"] == uri + "request.json"
    assert env["ML_IMAGE_URI"] == receipt["image_uri"]
    assert read_inputs(objects, launcher_inputs(objects, env)) == (plan, data)
    for key in ("ML_REQUEST_URI", "ML_IMAGE_URI", "ML_JOB_NAME", "ML_REQUEST_SHA256"):
        with pytest.raises(ValueError):
            launcher_inputs(objects, {**env, key: env[key] + "x"})
    assert handle.provider_job_id == body["TrainingJobArn"]
    assert handle.job_name == job.job_name


@pytest.mark.parametrize(
    "change",
    [
        {"timeout_seconds": 2419201},
        {"timeout_seconds": 0},
        {"max_concurrent_jobs": 0},
        {"instance_count": 2},
        {"instance_type": "bad"},
        {"instance_type": "ml.g5.xlarge"},
        {"region": "eu-west-1"},
        {"device": "cuda"},
        {"s3_prefix": "s3://user:password@example-ml/runs"},
    ],
)
def test_invalid_dispatch_never_creates(profile, prepare, service, submit, change):
    profile = profile.model_copy(update=change)
    with pytest.raises(ValueError):
        submit(prepare(target=profile), target=profile)
    assert not service.creates


def test_reject_changed_location_profile_plan_and_receipt(
    prepare, objects, profile, service, submit
):
    inputs = prepare()
    with pytest.raises(ValueError):
        submit(inputs, uri="s3://other/input.json")
    with pytest.raises(ValueError):
        submit(inputs, target=profile.model_copy(update={"timeout_seconds": 500}))
    with pytest.raises(ValueError):
        submit(prepare("other", runtime_digest="4" * 64))
    key = inputs.request.prefix + "plan.json"
    objects.data[key] = ("v1", b"{}")
    with pytest.raises(ValueError):
        submit(inputs)
    assert not service.creates


def test_reconcile_dropped_response_and_fail_closed_on_name_collision(prepare, submit, service):
    inputs = prepare()
    service.drop = True
    handle = submit(inputs)
    assert submit(inputs).provider_job_id == handle.provider_job_id
    with pytest.raises(ValueError):
        submit(prepare("wrong-run"))
    body = service.jobs[handle.job_name]
    body["AlgorithmSpecification"]["TrainingImage"] = "changed"
    with pytest.raises(ValueError):
        handle.cancel()
    with pytest.raises(ValueError):
        submit(inputs)
    assert service.creates == [handle.job_name] and not service.stops


def test_invisible_accepted_job_holds_capacity_and_recovers(prepare, submit, service):
    first = prepare()
    other = prepare("other", request_id="other")
    service.visible = False
    service.drop = True
    with pytest.raises(TimeoutError):
        submit(first)
    with pytest.raises(ConcurrencyLimit):
        submit(other)
    service.visible = True
    handle = submit(first)
    assert service.creates == [handle.job_name]
    service.visible = False
    with pytest.raises(LookupError):
        submit(first)
    assert service.creates == [handle.job_name]


def test_rejection_does_not_consume_capacity(prepare, service, submit):
    service.deny = True
    with pytest.raises(Exception, match="AccessDeniedException"):
        submit(prepare())
    service.deny = False
    assert submit(prepare("next", request_id="other")).run_id == "next"


def test_provider_errors_are_not_absence(monkeypatch, service, submit, prepare):
    def deny(**kwargs):
        raise PermissionError("no access")

    monkeypatch.setattr(service, "describe_training_job", deny)
    with pytest.raises(PermissionError):
        submit(prepare())
    assert not service.creates


@pytest.mark.parametrize("same", [True, False])
def test_concurrent_clients_share_capacity_and_provider_identity(
    objects, profile, service, monkeypatch, prepare, same
):
    # Make the fixture's create-once check atomic like the shared store contract.
    lock = RLock()

    def synchronized(func):
        def call(*args):
            with lock:
                return func(*args)

        return call

    for method in ("put", "get", "keys"):
        monkeypatch.setattr(objects, method, synchronized(getattr(objects, method)))

    # Force both clients to claim the first generation before either can write.
    first_write = Barrier(2)
    put = objects.put

    def race_put(key, data):
        if key.endswith("/00000000000000000001.json"):
            first_write.wait(timeout=5)
        return put(key, data)

    monkeypatch.setattr(objects, "put", race_put)

    first = prepare()
    second = first if same else prepare("other", request_id="other")
    barrier = Barrier(2)

    def race(inputs):
        class Client:
            initial = True

            def create_training_job(self, **kwargs):
                # Exercise duplicate-name recovery even when neither describe saw a job.
                if same:
                    barrier.wait(timeout=5)
                return service.create_training_job(**kwargs)

            def describe_training_job(self, **kwargs):
                if self.initial:
                    self.initial = False
                    try:
                        return service.describe_training_job(**kwargs)
                    finally:
                        barrier.wait(timeout=5)
                return service.describe_training_job(**kwargs)

        backend = SageMakerBackend(Client(), objects)
        uri = profile.s3_prefix + "/" + inputs.request.prefix + "request.json"
        try:
            return backend.submit(profile, inputs, request_uri=uri).provider_job_id
        except ConcurrencyLimit:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(race, [first, second]))
    assert len(service.creates) == (2 if same else 1)
    assert len(service.jobs) == 1
    arn = next(iter(service.jobs.values()))["TrainingJobArn"]
    assert results.count(arn) == (2 if same else 1)
    assert results.count(None) == (0 if same else 1)


def test_two_slots_stopping_counts_terminal_releases(profile, prepare, submit, service):
    target = profile.model_copy(update={"max_concurrent_jobs": 2})

    def send(name):
        return submit(prepare(name, request_id=name, target=target), target=target)

    first = send("first")
    send("second")
    first.cancel()
    with pytest.raises(ConcurrencyLimit):
        send("third")
    service.jobs[first.job_name]["TrainingJobStatus"] = "Stopped"
    assert send("third").run_id == "third"


def test_retry_checks_known_parent_before_creating(prepare, submit, service):
    first = submit(prepare())
    second = prepare("retry", retry_of="run-1", attempt=2)
    with pytest.raises(ValueError, match="retry_of"):
        submit(second)
    service.jobs[first.job_name]["TrainingJobStatus"] = "Completed"
    with pytest.raises(ValueError, match="retry_of"):
        submit(second)
    assert service.creates == [first.job_name]


def test_failed_second_lookup_releases_unissued_call(prepare, submit, service, monkeypatch):
    describe = service.describe_training_job
    calls = 0

    def interrupted(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("interrupted lookup")
        return describe(**kwargs)

    monkeypatch.setattr(service, "describe_training_job", interrupted)
    with pytest.raises(OSError, match="interrupted lookup"):
        submit(prepare())
    assert not service.creates
    assert submit(prepare("next", request_id="next")).run_id == "next"


def test_client_region_and_arn_are_bound(prepare, submit, service):
    inputs = prepare()
    service.meta = type("Meta", (), {"region_name": "eu-west-1"})
    with pytest.raises(ValueError, match="region"):
        submit(inputs)
    assert not service.creates
    service.meta.region_name = "us-east-1"
    handle = submit(inputs)
    service.jobs[handle.job_name]["TrainingJobArn"] = "wrong"
    with pytest.raises(ValueError, match="ARN"):
        handle.cancel()
    assert not service.stops


@pytest.mark.parametrize("missing", [True, False])
def test_describe_validation_error_only_allows_create_when_absent(
    missing, service, prepare, submit, monkeypatch
):
    from fake_training import ServiceError

    def absent(**kwargs):
        error = ServiceError("ValidationException")
        if missing:
            error.response["Error"]["Message"] = "Requested resource not found."
        raise error

    monkeypatch.setattr(service, "describe_training_job", absent)
    if missing:
        assert submit(prepare()).run_id == "run-1"
        assert len(service.creates) == 1
    else:
        with pytest.raises(ServiceError):
            submit(prepare())
        assert not service.creates

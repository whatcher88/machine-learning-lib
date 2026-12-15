"""Service-shaped doubles. The only state shared between submitters is remote."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from threading import Lock

import pytest
import yaml

from machine_learning_lib.backends.cloud.objects import stage
from machine_learning_lib.backends.cloud.request import TrainingRequest
from machine_learning_lib.config._schema import SageMaker
from machine_learning_lib.results._tables import canonical


class ServiceError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code, "Message": "synthetic"}}


class Training:
    def __init__(self):
        self.jobs = {}
        self.creates = []
        self.stops = []
        self.drop = False
        self.deny = False
        self.visible = True
        self.lock = Lock()

    def describe_training_job(self, *, TrainingJobName):
        with self.lock:
            if self.visible and TrainingJobName in self.jobs:
                return self.jobs[TrainingJobName].copy()
        raise ServiceError("ResourceNotFound")

    def create_training_job(self, **body):
        name = body["TrainingJobName"]
        with self.lock:
            self.creates.append(name)
            if self.deny:
                raise ServiceError("AccessDeniedException")
            if name in self.jobs:
                raise ServiceError("ResourceInUse")
            arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/" + name
            self.jobs[name] = dict(body, TrainingJobArn=arn, TrainingJobStatus="InProgress")
        if self.drop:
            raise TimeoutError("lost create response")
        return {"TrainingJobArn": arn}

    def stop_training_job(self, *, TrainingJobName):
        self.stops.append(TrainingJobName)
        self.jobs[TrainingJobName]["TrainingJobStatus"] = "Stopping"
        if self.drop:
            raise TimeoutError("lost stop response")
        return {}


@pytest.fixture
def service():
    return Training()


@pytest.fixture
def profile():
    path = Path(__file__).parents[2] / "fixtures/sagemaker.yaml"
    return SageMaker.model_validate(yaml.safe_load(path.read_bytes())["profiles"]["remote"])


@pytest.fixture
def prepare(objects, example_request, profile):
    snapshot = example_request.dataset.uri.read_bytes()

    def build(
        run_id="run-1",
        *,
        request_id="request-1",
        attempt=1,
        retry_of=None,
        target=profile,
        **overrides,
    ):
        receipt = {
            "schema_version": 1,
            "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/example-cpu@sha256:"
            + "1" * 64,
            "base_digest": "sha256:" + "2" * 64,
            "runtime_digest": "3" * 64,
            "package_digest": None,
            "package_versions": {},
            "catalog": [],
            "device": "cpu",
        }
        plan = json.loads(canonical(asdict(example_request)))
        plan.update(
            backend="sagemaker",
            profile="remote",
            request_id=request_id,
            resources=target.model_dump(exclude={"backend"}),
            cloud=receipt,
            runtime_digest=receipt["runtime_digest"],
            package_digest=None,
            package_versions={},
            snapshot=sha256(snapshot).hexdigest(),
        )
        plan.update(overrides)
        request = TrainingRequest.from_plan(plan, run_id=run_id, attempt=attempt, retry_of=retry_of)
        return stage(objects, request, plan, snapshot)

    return build


@pytest.fixture
def submit(objects, service, profile):
    from machine_learning_lib.backends.cloud.sagemaker import SageMakerBackend

    def send(inputs, *, target=profile, uri=None, **options):
        location = target.s3_prefix.rstrip("/") + "/" + inputs.request.prefix + "request.json"
        return SageMakerBackend(service, objects, **options).submit(
            target, inputs, request_uri=uri or location
        )

    return send

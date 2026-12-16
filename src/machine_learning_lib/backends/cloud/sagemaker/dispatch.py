"""Bind the training API payload and launcher environment to the same staged bytes."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from ....config._schema import SageMaker
from ....results._experiments import default_id
from ..images import ImageReceipt
from ..objects import ArtifactStore, Inputs
from ..request import Identifier


def validate_resources(profile: SageMaker, image: ImageReceipt) -> None:
    # Each worker executes the whole fit and publishes one immutable manifest.
    if profile.instance_count != 1:
        raise ValueError("SageMaker currently requires one training instance")
    if profile.timeout_seconds > 28 * 86400:
        raise ValueError("SageMaker timeout_seconds exceeds 28 days")
    instance = profile.instance_type
    if not re.fullmatch(r"ml\.[cmrtgp]\d[a-z0-9-]*\.(?:medium|large|\d*xlarge)", instance):
        raise ValueError("Expected a CPU or CUDA training instance_type")
    gpu = instance.startswith(("ml.g", "ml.p"))
    if gpu != (profile.device == "cuda") or image.device != profile.device:
        raise ValueError("Image, instance and profile device disagree")
    if image.image_uri.split(".")[3] != profile.region:
        raise ValueError("Training image region differs from profile")
    prefix = urlsplit(profile.s3_prefix)
    if (
        prefix.scheme != "s3"
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*[a-z0-9]", prefix.netloc)
        or prefix.query
        or prefix.fragment
        or ".." in prefix.path.split("/")
        or any(c.isspace() for c in profile.s3_prefix)
    ):
        raise ValueError("Expected a credential-free S3 prefix")


@dataclass(frozen=True)
class Dispatch:
    inputs: Inputs
    profile: SageMaker
    profile_name: str
    request_sha256: str
    experiment_id: str

    @classmethod
    def load(cls, store: ArtifactStore, project: str, run_id: str):
        identifier = TypeAdapter(Identifier)
        identifier.validate_python(project, strict=True)
        identifier.validate_python(run_id, strict=True)
        prefix = f"projects/{project}/runs/{run_id}/"
        data = store.get(prefix + "request.json")
        inputs = Inputs.model_validate_json(data)
        job = inputs.request
        if job.prefix != prefix:
            raise ValueError("Unexpected staged request owner")
        plan = inputs.read_plan(store)
        profile = SageMaker.model_validate({**plan["resources"], "backend": plan["backend"]})
        image = ImageReceipt.model_validate_json(json.dumps(plan["cloud"]))
        validate_resources(profile, image)
        if (
            image.runtime_digest != job.runtime_digest
            or image.package_digest != job.package_digest
            or image.package_versions != plan["package_versions"]
        ):
            raise ValueError("Image receipt differs from the pinned runtime or wheel")
        experiment_id = plan.get("experiment_id", default_id(job.request_id))
        return cls(inputs, profile, plan["profile"], sha256(data).hexdigest(), experiment_id)

    @property
    def run_uri(self) -> str:
        return self.profile.s3_prefix.rstrip("/") + "/" + self.inputs.request.prefix

    @property
    def environment(self) -> dict[str, str]:
        job = self.inputs.request
        return {
            "ML_REQUEST_URI": self.run_uri + "request.json",
            "ML_REQUEST_SHA256": self.request_sha256,
            "ML_IMAGE_URI": job.image_uri,
            "ML_JOB_NAME": job.job_name,
            "ML_S3_PREFIX": self.profile.s3_prefix,
            "ML_REGION": self.profile.region,
        }

    def payload(self) -> dict:
        job, profile = self.inputs.request, self.profile
        if any(len(value) > 512 for value in self.environment.values()):
            raise ValueError("SageMaker environment values must fit in 512 characters")
        return {
            "TrainingJobName": job.job_name,
            "RoleArn": profile.role_arn,
            "AlgorithmSpecification": {
                "TrainingImage": job.image_uri,
                "TrainingInputMode": "File",
            },
            "ResourceConfig": {
                "InstanceType": profile.instance_type,
                "InstanceCount": profile.instance_count,
                "VolumeSizeInGB": 30,
            },
            "StoppingCondition": {"MaxRuntimeInSeconds": profile.timeout_seconds},
            "OutputDataConfig": {"S3OutputPath": self.run_uri + "sagemaker/"},
            "Environment": self.environment,
        }

    def verify_description(self, response: dict) -> None:
        # Describe includes service defaults in addition to the fields we submitted.
        for field, expected in self.payload().items():
            actual = response.get(field)
            if isinstance(expected, dict) and isinstance(actual, dict):
                actual = {k: actual.get(k) for k in expected}
            if expected != actual:
                raise ValueError(f"SageMaker job differs from staged request in {field}")


def launcher_inputs(store: ArtifactStore, environment: Mapping[str, str]) -> Inputs:
    """Bind store to ML_S3_PREFIX in ML_REGION, then pass the result to read_inputs."""
    prefix = environment["ML_S3_PREFIX"].rstrip("/") + "/"
    uri = environment["ML_REQUEST_URI"]
    match = re.fullmatch(r"projects/([^/]+)/runs/([^/]+)/request\.json", uri.removeprefix(prefix))
    if not match or not uri.startswith(prefix):
        raise ValueError("Invalid staged request URI")
    dispatch = Dispatch.load(store, *match.groups())
    if any(environment.get(k) != v for k, v in dispatch.environment.items()):
        raise ValueError("Launcher environment differs from staged request")
    return dispatch.inputs

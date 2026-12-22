"""Run a project's dataset.py in a SageMaker Processing job and wait for its dataset."""

import json
import sys
import time
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import aws
from .images import image_receipt
from .request import Identifier, ImageURI, Record
from .s3 import S3ArtifactStore
from .sagemaker.dispatch import validate_resources

# SageMaker shows the text of this file, up to 1 KB, as the job's exit message.
MESSAGE = Path("/opt/ml/output/message")


class PrepareRequest(Record):
    """The whole input of a job. The script reads its data and earlier models from S3."""

    project_name: Identifier
    image_uri: ImageURI
    marker: str
    script: str
    parameters: dict[str, str | int | float | bool | None]


def prepare_remote(project, name: str, script: str, parameters: Mapping) -> dict:
    """Start one billable job. Return what ml task prepare returns on this computer."""
    for value in parameters.values():
        if isinstance(value, str) and value.startswith(("./", "../", "/", "~")):
            raise ValueError(f"SageMaker cannot read {value}. Use an s3:// address")
    profile = aws.profile_for(project, name)
    image = image_receipt(project, profile)
    validate_resources(profile, image)
    clients = aws.session(profile.region)
    store = aws.storage(clients, profile, aws.account_id(clients, profile))
    aws.check_target(clients, profile, image.image_uri)

    job = f"ml-prepare-{uuid4().hex}"
    folder = f"projects/{project.marker.project_name}/prepare/{job}/"
    request = PrepareRequest(
        schema_version=1,
        project_name=project.marker.project_name,
        image_uri=image.image_uri,
        marker=(project.root / "mlproject.yaml").read_text(encoding="utf-8"),
        script=script,
        parameters=dict(parameters),
    )
    data = request.model_dump_json().encode()
    store.put(folder + "request.json", data)
    sagemaker = clients.client("sagemaker")
    sagemaker.create_processing_job(
        ProcessingJobName=job,
        RoleArn=profile.role_arn,
        AppSpecification={
            "ImageUri": image.image_uri,
            "ContainerEntrypoint": [
                *("python", "-I", "-B", "-m", "machine_learning_lib.backends.cloud.container")
            ],
            "ContainerArguments": ["prepare"],
        },
        ProcessingResources={
            "ClusterConfig": {
                "InstanceType": profile.instance_type,
                "InstanceCount": 1,
                "VolumeSizeInGB": 30,
            }
        },
        StoppingCondition={"MaxRuntimeInSeconds": profile.timeout_seconds},
        Environment={
            "ML_REGION": profile.region,
            "ML_S3_PREFIX": profile.s3_prefix,
            "ML_PREPARE_FOLDER": folder,
            "ML_REQUEST_SHA256": sha256(data).hexdigest(),
        },
    )
    print(f"Started SageMaker job {job}. It continues if you stop waiting.", file=sys.stderr)
    status = _wait(sagemaker, job)
    if status["ProcessingJobStatus"] == "Completed":
        return json.loads(store.get(folder + "result.json"))
    reason = status.get("ExitMessage") or status.get("FailureReason")
    if status["ProcessingJobStatus"] == "Stopped":
        reason = reason or f"Check timeout_seconds, now {profile.timeout_seconds}, in {name!r}"
    raise RuntimeError(f"{job} {status['ProcessingJobStatus'].lower()}. {reason or ''}".strip())


def _wait(sagemaker, job: str) -> dict:
    while True:
        status = sagemaker.describe_processing_job(ProcessingJobName=job)
        if status["ProcessingJobStatus"] in {"Completed", "Failed", "Stopped"}:
            return status
        time.sleep(5)


def run_request(environment: Mapping[str, str]) -> dict:
    """Prepare the dataset inside the job, exactly as on a computer with these two files."""
    from ...api.datasets import load_prepare, prepare_dataset
    from ...config import open_project

    try:
        clients = aws.session(environment["ML_REGION"])
        store = S3ArtifactStore(clients.client("s3"), s3_prefix=environment["ML_S3_PREFIX"])
        folder = environment["ML_PREPARE_FOLDER"]
        data = store.get(folder + "request.json")
        if sha256(data).hexdigest() != environment["ML_REQUEST_SHA256"]:
            raise ValueError("The stored request differs from the submitted one")
        request = PrepareRequest.model_validate_json(data)
        with TemporaryDirectory(prefix="ml-prepare-") as root:
            (Path(root) / "mlproject.yaml").write_text(request.marker, encoding="utf-8")
            (Path(root) / "dataset.py").write_text(request.script, encoding="utf-8")
            project = open_project(root)
            prepare, script = load_prepare(project)
            result = prepare_dataset(project, prepare, script, request.parameters)
        store.put(folder + "result.json", json.dumps(result).encode())
        return result
    except Exception as exc:
        MESSAGE.parent.mkdir(parents=True, exist_ok=True)
        MESSAGE.write_text(f"{type(exc).__name__}: {exc}"[:1000], encoding="utf-8")
        raise

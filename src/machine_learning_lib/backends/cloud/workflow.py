"""Bind one validated recipe to a regional store and a recoverable provider job."""

import json
import logging
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from ...config._schema import SageMaker
from ...results._experiments import default_id
from ...results._tables import digest
from ...tracking import sync_runs
from ..publication import tracker_for
from . import aws
from .images import ImageReceipt
from .objects import stage
from .request import TrainingRequest
from .s3 import S3Source
from .sagemaker import JobHandle, JobNotFound, SageMakerBackend
from .sagemaker.dispatch import Dispatch, validate_resources

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Submission:
    account_id: str
    profile: SageMaker
    backend: SageMakerBackend
    job: TrainingRequest
    snapshot: bytes
    experiment_id: str

    def preview(self) -> dict:
        return {
            "account_id": self.account_id,
            "region": self.profile.region,
            "instance_type": self.profile.instance_type,
            "timeout_seconds": self.profile.timeout_seconds,
            "s3_prefix": self.profile.s3_prefix,
            "image_uri": self.job.image_uri,
            "input_sha256": self.job.input_sha256,
            "run_id": self.job.run_id,
            "experiment_id": self.experiment_id,
            "job_name": self.job.job_name,
            "attempt": self.job.attempt,
            "retry_of": self.job.retry_of,
        }

    def submit(self, plan: dict) -> JobHandle:
        inputs = stage(self.backend.store, self.job, plan, self.snapshot)
        uri = self.profile.s3_prefix.rstrip("/") + "/" + self.job.prefix + "request.json"
        return self.backend.submit(self.profile, inputs, request_uri=uri)


def _attempt(plan, number=1, parent=None):
    # Separate processes derive the same key even if neither received a create response.
    run_id = "cloud-" + digest([plan["project_name"], plan["request_id"], number])[:40]
    return TrainingRequest.from_plan(plan, run_id=run_id, attempt=number, retry_of=parent)


def _select_attempt(backend, plan, job, retry_failed):
    # Ordinary replay follows the existing lineage without allocating a new attempt.
    previous = None
    while True:
        key = job.prefix + "request.json"
        if key not in backend.store.keys(key):
            break
        previous = Dispatch.load(backend.store, job.project_name, job.run_id)
        if previous.inputs.request != job:
            raise ValueError("Conflicting plan for this request ID")
        job = _attempt(plan, job.attempt + 1, job.run_id)

    if previous is None:
        return job
    if retry_failed:
        try:
            status = backend.inspect(previous)
        except JobNotFound:
            # Staged before interruption. The submitter reconciles again before create.
            return previous.inputs.request
        if status.status in {"Failed", "Stopped"}:
            return job
    return previous.inputs.request


def preflight(project, plan, *, retry_failed=False, tracker=None) -> Submission:
    """Read the exact snapshot and verify access before any staging or paid work."""
    job = _attempt(plan)
    profile = aws.profile_for(project, plan["profile"])
    if plan["resources"] != profile.model_dump(exclude={"backend"}):
        raise ValueError("SageMaker profile changed since validation")
    image = ImageReceipt.model_validate_json(json.dumps(plan["cloud"]))
    validate_resources(profile, image)
    snapshot = Path(plan["dataset"]["uri"]).read_bytes()
    if sha256(snapshot).hexdigest() != job.input_sha256:
        raise ValueError("Input snapshot changed since validation")
    clients = aws.session(profile.region)
    account = aws.account_id(clients, profile)
    store = aws.storage(clients, profile, account)
    aws.check_target(clients, profile, job.image_uri)
    backend = aws.backend(clients, store)
    job = _select_attempt(backend, plan, job, retry_failed)
    if settings := plan.get("tracking"):
        # The job publishes only with a secret. Otherwise the caller publishes after sync.
        remote = settings["required"] or settings.get("secret_arn")
        if tracker is None and remote and "wandb" not in image.package_versions:
            raise ValueError("Training image is missing wandb")
        if (
            tracker is None
            and plan["tracking"]["required"]
            and not plan["tracking"].get("secret_arn")
        ):
            raise ValueError("Required cloud tracking needs a W&B secret_arn")
        if not settings.get("secret_arn"):
            _log.warning(
                "The job cannot reach W&B without tracking.secret_arn. "
                "Its run will appear there after ml sync."
            )
        provider = tracker_for(project, tracker)
        try:
            provider.lookup(job.project_name, job.run_id)
        except Exception as exc:
            if plan["tracking"]["required"]:
                raise ValueError("Required W&B tracking is unavailable") from exc
    experiment_id = plan.get("experiment_id", default_id(job.request_id))
    return Submission(account, profile, backend, job, snapshot, experiment_id)


def source(project, name):
    profile = aws.profile_for(project, name)
    clients = aws.session(profile.region)
    store = aws.storage(clients, profile, aws.account_id(clients, profile))
    return S3Source(store, project_name=project.marker.project_name)


def resume(project, name, run_id):
    profile = aws.profile_for(project, name)
    clients = aws.session(profile.region)
    store = aws.storage(clients, profile, aws.account_id(clients, profile))
    dispatch = Dispatch.load(store, project.marker.project_name, run_id)
    if dispatch.profile != profile or (name is not None and dispatch.profile_name != name):
        raise ValueError("Stored job belongs to a different profile")
    return aws.backend(clients, store).resume(project.marker.project_name, run_id)


def run_remote(project, plan, store, *, retry_failed, tracker):
    submission = preflight(project, plan, retry_failed=retry_failed, tracker=tracker)
    job = submission.submit(plan)
    status = job.wait(timeout=submission.profile.timeout_seconds + 900)
    if status.status != "Completed":
        raise RuntimeError(f"SageMaker run {job.run_id} ended with status {status.status}")
    if job.completion() is None:
        raise RuntimeError(f"Missing completion for {job.run_id}. Retry sync by run ID.")
    remote = S3Source(submission.backend.store, project_name=store.project_name)
    (row,) = sync_runs(store, remote, run_id=job.run_id, tracker=tracker_for(project, tracker))
    if row["status"] == "pending":
        raise RuntimeError(f"Import pending for {job.run_id}. Retry sync by run ID.")
    if plan.get("tracking", {}).get("required") and row["tracking"]["status"] != "confirmed":
        raise RuntimeError(f"Run {job.run_id} was imported. Retry tracking by run ID.")
    return store.get_run(job.run_id)

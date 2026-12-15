"""One attempt, addressed by its provider name and immutable request digest."""

import math
from collections.abc import Iterator
from datetime import datetime
from typing import Literal

from ..objects import ArtifactStore, ObjectRef
from ..outputs import Completion
from ..request import Identifier, Record, Sha256
from .dispatch import Dispatch


class JobIdentity(Record):
    project_name: Identifier
    run_id: Identifier
    request_sha256: Sha256
    job_name: str
    provider_job_id: str
    attempt: int
    retry_of: Identifier | None

    @classmethod
    def expected(cls, dispatch: Dispatch):
        job = dispatch.inputs.request
        profile = dispatch.profile
        _, partition, _, _, account, _ = profile.role_arn.split(":", 5)
        arn = f"arn:{partition}:sagemaker:{profile.region}:{account}:training-job/{job.job_name}"
        return cls(
            schema_version=1,
            project_name=job.project_name,
            run_id=job.run_id,
            request_sha256=dispatch.request_sha256,
            job_name=job.job_name,
            provider_job_id=arn,
            attempt=job.attempt,
            retry_of=job.retry_of,
        )


class JobStatus(JobIdentity):
    status: Literal["InProgress", "Stopping", "Completed", "Stopped", "Failed", "Deleting"]
    secondary_status: str | None
    failure_reason: str | None
    created_at: str | None
    started_at: str | None
    ended_at: str | None

    @property
    def terminal(self) -> bool:
        return self.status in {"Completed", "Stopped", "Failed"}


class JobNotFound(LookupError):
    """A named attempt was not visible. A recorded acceptance forbids resubmission."""


def error_code(exc: Exception) -> str | None:
    return getattr(exc, "response", {}).get("Error", {}).get("Code")


def _timestamp(value):
    return value.isoformat() if isinstance(value, datetime) else value


def _optional(store: ArtifactStore, key: str) -> bytes | None:
    # The store contract doesn't prescribe a missing-key exception.
    return store.get(key) if key in store.keys(key) else None


class JobHandle:
    """Only the submitting backend can create a job. All handle operations reconnect."""

    def __init__(self, dispatch: Dispatch, store: ArtifactStore, client, logs_client, clock):
        self._dispatch = dispatch
        self._store = store
        self._client = client
        self._logs = logs_client
        self._clock = clock
        self._identity = JobIdentity.expected(dispatch)
        self._root = dispatch.inputs.request.prefix + "sagemaker/"
        saved = _optional(store, self._root + "job.json")
        if saved is not None and JobIdentity.model_validate_json(saved) != self._identity:
            raise ValueError("Stored SageMaker identity disagrees with staged request")
        self._accepted = saved is not None

    @property
    def run_id(self) -> str:
        return self._identity.run_id

    @property
    def experiment_id(self) -> str:
        return self._dispatch.experiment_id

    @property
    def job_name(self) -> str:
        return self._identity.job_name

    @property
    def provider_job_id(self) -> str:
        return self._identity.provider_job_id

    @property
    def attempt(self) -> int:
        return self._identity.attempt

    @property
    def retry_of(self) -> str | None:
        return self._identity.retry_of

    def _accept(self, response: dict, *, record=True) -> None:
        if response.get("TrainingJobArn") != self.provider_job_id:
            raise ValueError("Unexpected SageMaker job ARN")
        if record and not self._accepted:
            ObjectRef.write(
                self._store, self._root + "job.json", self._identity.model_dump_json().encode()
            )
            self._accepted = True

    def status(self, *, record=True) -> JobStatus:
        """Verify provider ownership before trusting state or recording terminal evidence."""
        key = self._root + "terminal.json"
        saved = _optional(self._store, key)
        if saved is not None:
            status = JobStatus.model_validate_json(saved)
            if (
                not status.terminal
                or status.model_dump(include=JobIdentity.model_fields.keys())
                != self._identity.model_dump()
            ):
                raise ValueError("Invalid SageMaker terminal evidence")
            return status
        try:
            response = self._client.describe_training_job(TrainingJobName=self.job_name)
        except Exception as exc:
            # DescribeTrainingJob can use ValidationException for a missing name.
            # All other validation failures must prevent a subsequent Create.
            code = error_code(exc)
            message = getattr(exc, "response", {}).get("Error", {}).get("Message")
            if code in {"ResourceNotFound", "ResourceNotFoundException"} or (
                code == "ValidationException" and message == "Requested resource not found."
            ):
                raise JobNotFound(self.job_name) from exc
            raise
        self._dispatch.verify_description(response)
        self._accept(response, record=record)
        status = JobStatus(
            **self._identity.model_dump(),
            status=response["TrainingJobStatus"],
            secondary_status=response.get("SecondaryStatus"),
            failure_reason=response.get("FailureReason"),
            created_at=_timestamp(response.get("CreationTime")),
            started_at=_timestamp(response.get("TrainingStartTime")),
            ended_at=_timestamp(response.get("TrainingEndTime")),
        )
        if record and status.terminal:
            ObjectRef.write(self._store, key, status.model_dump_json().encode())
        return status

    def wait(self, *, timeout: float | None = None, poll_interval: float = 5) -> JobStatus:
        """Return any terminal state. A caller deadline never stops the provider job."""
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("Expected a finite positive poll interval")
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("Expected a finite nonnegative timeout")
        deadline = self._clock.monotonic() + timeout if timeout is not None else math.inf
        while True:
            try:
                status = self.status()
            except JobNotFound:
                # A freshly accepted ARN may not be visible to Describe yet.
                if not self._accepted or timeout is None:
                    raise
            else:
                if status.terminal:
                    return status
            remaining = deadline - self._clock.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Still waiting for {self.job_name} (run {self.run_id})")
            self._clock.sleep(min(remaining, poll_interval))

    def cancel(self) -> JobStatus:
        """Stop only a verified live attempt. Stopping still occupies capacity."""
        status = self.status()
        if status.status != "InProgress":
            return status
        try:
            self._client.stop_training_job(TrainingJobName=self.job_name)
        except Exception:
            status = self.status()
            if status.status == "InProgress":
                raise
            return status
        return self.status()

    def logs(self, *, start_time: int | None = None) -> Iterator[dict]:
        """Yield CloudWatch events for this attempt, starting at epoch milliseconds."""
        if self._logs is None:
            raise ValueError("Expected a CloudWatch Logs client")
        params = {
            "logGroupName": "/aws/sagemaker/TrainingJobs",
            "logStreamNamePrefix": self.job_name + "/",
        }
        if start_time is not None:
            params["startTime"] = start_time
        while True:
            try:
                page = self._logs.filter_log_events(**params)
            except Exception as exc:
                if error_code(exc) == "ResourceNotFoundException":
                    return
                raise
            yield from page["events"]
            token = page.get("nextToken")
            if not token or token == params.get("nextToken"):
                return
            params["nextToken"] = token

    def completion(self) -> Completion | None:
        """Return a matching manifest once published. CloudSource verifies the payloads."""
        if self.status().status != "Completed":
            return None
        inputs = self._dispatch.inputs
        data = _optional(self._store, inputs.request.prefix + "manifest.json")
        if data is None:
            return None
        completion = Completion.model_validate_json(data)
        completion.check(inputs.request.project_name, self.run_id)
        plan = inputs.read_plan(self._store)
        if (
            completion.inputs != inputs
            or completion.template != plan["model_name"]
            or completion.receipt["task"] != plan["task"]
        ):
            raise ValueError("Completion disagrees with staged inputs")
        return completion

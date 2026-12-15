"""Submit or rediscover a single SageMaker training attempt without importing an SDK."""

import time

from ....config._schema import SageMaker
from ..objects import ArtifactStore, Inputs
from .capacity import Capacity
from .dispatch import Dispatch
from .handle import JobHandle, JobNotFound, error_code


class SageMakerBackend:
    """Use a regional training client, a profile-bound store and optional CloudWatch Logs."""

    def __init__(self, client, store: ArtifactStore, *, logs_client=None, clock=time):
        self.client = client
        self.store = store
        self.logs_client = logs_client
        self.clock = clock

    def _handle(self, dispatch: Dispatch) -> JobHandle:
        for client in (self.client, self.logs_client):
            region = getattr(getattr(client, "meta", None), "region_name", None)
            if region is not None and region != dispatch.profile.region:
                raise ValueError("Provider client region differs from SageMaker profile")
        return JobHandle(dispatch, self.store, self.client, self.logs_client, self.clock)

    def inspect(self, dispatch: Dispatch):
        """Read and verify provider status without committing evidence during a preview."""
        return self._handle(dispatch).status(record=False)

    def resume(self, project_name: str, run_id: str) -> JobHandle:
        """Reconnect from the trusted store without allocating or submitting a run."""
        handle = self._handle(Dispatch.load(self.store, project_name, run_id))
        handle.status()
        return handle

    def _reconcile(self, dispatch: Dispatch) -> tuple[JobHandle, bool]:
        handle = self._handle(dispatch)
        try:
            handle.status()
        except JobNotFound:
            if handle._accepted:
                raise
            return handle, False
        return handle, True

    def _check_parent(self, dispatch: Dispatch) -> None:
        job = dispatch.inputs.request
        if not job.retry_of:
            return
        key = f"projects/{job.project_name}/runs/{job.retry_of}/request.json"
        if key not in self.store.keys(key):
            return  # A fresh store may start at a later assigned attempt.
        previous = Dispatch.load(self.store, job.project_name, job.retry_of)
        parent = previous.inputs.request
        if (
            parent.plan_sha256 != job.plan_sha256
            or parent.attempt + 1 != job.attempt
            or self._handle(previous).status().status not in {"Failed", "Stopped"}
        ):
            raise ValueError("Conflicting SageMaker retry_of or previous attempt")

    def submit(self, profile: SageMaker, inputs: Inputs, *, request_uri: str) -> JobHandle:
        """Submit staged inputs once. Replaying this call never increments the attempt."""
        job = inputs.request
        dispatch = Dispatch.load(self.store, job.project_name, job.run_id)
        if dispatch.inputs != inputs or profile != dispatch.profile:
            raise ValueError("Staged inputs or profile differ from the submitted request")
        if request_uri != dispatch.environment["ML_REQUEST_URI"]:
            raise ValueError("Request URI differs from the staged request location")
        payload = dispatch.payload()
        handle, found = self._reconcile(dispatch)
        if found:
            return handle
        self._check_parent(dispatch)

        def terminal(run_id):
            other = Dispatch.load(self.store, job.project_name, run_id)
            try:
                return self._handle(other).status().terminal
            except JobNotFound:
                # No proof of rejection. A response may have been lost after acceptance.
                return False

        capacity = Capacity(self.store, dispatch)
        capacity.reserve(terminal)
        # A concurrent submitter may have completed while we acquired capacity.
        try:
            handle, found = self._reconcile(dispatch)
        except Exception:
            capacity.release_rejected()
            raise
        if found:
            return handle
        try:
            result = self.client.create_training_job(**payload)
        except Exception as exc:
            if error_code(exc) in {
                "AccessDenied",
                "AccessDeniedException",
                "ResourceLimitExceeded",
                "ValidationException",
                "ResourceNotFound",
            }:
                capacity.release_rejected()
                raise
            # Includes a duplicate name or a socket timeout after provider acceptance.
            try:
                handle.status()
            except JobNotFound:
                raise exc from None
        else:
            handle._accept(result)
        return handle

"""Asynchronous cloud jobs. The YAML planner stays shared with synchronous runs."""

from uuid import uuid4

from ..backends.cloud import workflow
from ..backends.cloud.sagemaker import JobHandle
from .projects import _project
from .runs import validate


def submit(
    model,
    *,
    project=None,
    profile=None,
    task="train",
    request_id=None,
    retry_failed=False,
    tracker=None,
    dry_run=False,
    **options,
) -> JobHandle | dict:
    """Submit a SageMaker job or check its inputs and provider access without writing."""
    if retry_failed and request_id is None:
        raise ValueError("A retry requires a request ID")
    handle = _project(project)
    plan = validate(
        model,
        project=handle,
        profile=profile,
        task=task,
        request_id=str(uuid4()) if request_id is None else request_id,
        **options,
    )
    submission = workflow.preflight(handle, plan, retry_failed=retry_failed, tracker=tracker)
    return submission.preview() if dry_run else submission.submit(plan)


def run_handle(run_id, *, project=None, profile=None) -> JobHandle:
    """Recover an existing job using only its project, cloud profile and run ID."""
    return workflow.resume(_project(project), profile, run_id)

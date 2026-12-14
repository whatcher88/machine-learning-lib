"""Validate, resolve and run project requests."""

import json

from pydantic import TypeAdapter

from ..backends.local import dispatch
from ..types import ResolvedRequest, RunResult
from .evaluation import _evaluation_inputs
from .projects import _project


def validate(
    model,
    *,
    project=None,
    task="train",
    profile=None,
    request_id=None,
    frame=None,
    cache_dir=None,
    log_to_leaderboard=None,
    source=None,
    source_run_id=None,
    segments_file=None,
    read_object=None,
) -> dict:
    """Return the same effective plan as run without reserving or fitting."""
    handle = _project(project)
    return dispatch(
        handle,
        "validate",
        model,
        task=task,
        profile=profile,
        request_id=request_id,
        frame=frame,
        cache_dir=cache_dir,
        log_to_leaderboard=log_to_leaderboard,
        **_evaluation_inputs(
            handle, model, task, profile, source, source_run_id, segments_file, read_object
        ),
    )


def resolve(model, **kwargs) -> ResolvedRequest:
    payload = json.dumps(validate(model, **kwargs))
    return TypeAdapter(ResolvedRequest).validate_json(payload, strict=True)


def run(
    model,
    *,
    project=None,
    task="train",
    profile=None,
    request_id=None,
    retry_failed=False,
    frame=None,
    cache_dir=None,
    log_to_leaderboard=None,
    source=None,
    source_run_id=None,
    segments_file=None,
    read_object=None,
) -> RunResult:
    handle = _project(project)
    return dispatch(
        handle,
        "run",
        model,
        task=task,
        profile=profile,
        request_id=request_id,
        retry_failed=retry_failed,
        frame=frame,
        cache_dir=cache_dir,
        log_to_leaderboard=log_to_leaderboard,
        **_evaluation_inputs(
            handle, model, task, profile, source, source_run_id, segments_file, read_object
        ),
    )

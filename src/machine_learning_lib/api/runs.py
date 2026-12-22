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
    dataset_id=None,
    frame=None,
    cache_dir=None,
    log_to_leaderboard=None,
    agent=None,
    actor=None,
    experiment_id=None,
    experiment_label=None,
    baseline_run_id=None,
    max_runs=None,
    max_seconds=None,
    max_test_runs=None,
    hypothesis=None,
    parent_run_id=None,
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
        experiment_options={
            "experiment_id": experiment_id,
            "baseline_run_id": baseline_run_id,
            "max_runs": max_runs,
            "max_seconds": max_seconds,
            "max_test_runs": max_test_runs,
        },
        metadata={
            "agent": agent,
            "actor": actor,
            "experiment_label": experiment_label,
            "hypothesis": hypothesis,
            "parent_run_id": parent_run_id,
        },
        **_evaluation_inputs(
            handle,
            model,
            task,
            profile,
            source,
            source_run_id,
            segments_file,
            read_object,
            dataset_id,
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
    tracker=None,
    dataset_id=None,
    frame=None,
    cache_dir=None,
    log_to_leaderboard=None,
    agent=None,
    actor=None,
    experiment_id=None,
    experiment_label=None,
    baseline_run_id=None,
    max_runs=None,
    max_seconds=None,
    max_test_runs=None,
    hypothesis=None,
    parent_run_id=None,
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
        tracker=tracker,
        frame=frame,
        cache_dir=cache_dir,
        log_to_leaderboard=log_to_leaderboard,
        experiment_options={
            "experiment_id": experiment_id,
            "baseline_run_id": baseline_run_id,
            "max_runs": max_runs,
            "max_seconds": max_seconds,
            "max_test_runs": max_test_runs,
        },
        metadata={
            "agent": agent,
            "actor": actor,
            "experiment_label": experiment_label,
            "hypothesis": hypothesis,
            "parent_run_id": parent_run_id,
        },
        **_evaluation_inputs(
            handle,
            model,
            task,
            profile,
            source,
            source_run_id,
            segments_file,
            read_object,
            dataset_id,
        ),
    )

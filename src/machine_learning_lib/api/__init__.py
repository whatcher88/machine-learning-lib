"""Shared local application functions for Python, CLI and project handles."""

import json
from dataclasses import fields
from pathlib import Path

from pydantic import TypeAdapter

from ..artifacts.archive import _VerifiedArchive
from ..backends.local import dispatch
from ..config import Project, open_project
from ..config._schema import SegmentReport
from ..config._yaml import Document, read_yaml
from ..runtime import load_verified
from ..types import ResolvedRequest, RunResult
from .locations import resolve_archive, result_store


def _project(value) -> Project:
    return value if isinstance(value, Project) else open_project(value)


def project(path=None) -> Project:
    return _project(path)


def components(kind=None, *, project=None, cache_dir=None) -> list[dict]:
    return dispatch(_project(project), "components", kind=kind, cache_dir=cache_dir)


def _source(project, source, read_object):
    if source is None:
        return None
    if (
        isinstance(source, str)
        and "/" not in source
        and not source.endswith((".gz", ".tar"))
        and not (project.root / source).exists()
    ):
        source = f"duckdb://results/{source}/model"
    return resolve_archive(source, project, read_object=read_object)


def _evaluation_inputs(
    project, model, task, profile, source, source_run_id, segments_file, read_object
):
    if segments_file is not None and source_run_id is None:
        if not isinstance(source, str) or "/" in source:
            raise ValueError("A segments file requires a source run ID")
        source_run_id, source = source, None
    if source_run_id is None:
        return {"source": _source(project, source, read_object)}
    if task != "evaluate" or source is not None:
        raise ValueError("Use source_run_id only for evaluate and without a separate source")
    store = result_store(project)
    previous = store.get_run(source_run_id)
    if previous.status != "completed" or previous.model_uri is None or previous.template != model:
        raise ValueError("Select a completed training run of the same template")
    if profile and profile != previous.profile:
        raise ValueError("Reporting uses the source run's profile")
    segments = None
    if segments_file is not None:
        path = project.root / segments_file
        raw, _ = read_yaml(path)
        if set(raw) == {"evaluation"}:
            raw = raw["evaluation"]
        segments = Document(path, raw).validate(SegmentReport).segments
    scoring = {}
    if "operating_points" in previous.artifacts:
        points = previous.table("operating_points")
        if len(points) != 1 or points.at[0, "metric"] != "recall_at_1pct_fpr":
            raise ValueError("Expected the original global binary operating point")
        scoring["threshold"] = points.at[0, "threshold"]
    return {
        "source": resolve_archive(previous.model_uri, project),
        "replay": {
            "run_id": previous.run_id,
            "plan": store.get_plan(previous.run_id),
            "metrics": previous.metrics,
            "segments": segments,
            "scoring": scoring,
        },
    }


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


def get_run(run_id, *, project=None) -> RunResult:
    return result_store(_project(project)).get_run(run_id)


def describe(result: RunResult) -> dict:
    """A JSON-friendly summary without reading result tables or model bytes."""
    body = {
        f.name: getattr(result, f.name)
        for f in fields(result)
        if f.name not in ("table", "artifacts")
    }
    body["artifacts"] = {k: vars(v) for k, v in result.artifacts.items()}
    return body


def inspect_run(run_id, *, project=None) -> dict:
    store = result_store(_project(project))
    return {
        **describe(store.get_run(run_id)),
        "plan": store.get_plan(run_id),
        "tables": store.table_descriptors(run_id),
    }


def export(run_id, name="model", *, project=None, path=None, format=None) -> Path:
    handle = _project(project)
    store = result_store(handle)
    if name == "model":
        if format is not None:
            raise ValueError("The model format is fixed")
        destination = Path(path) if path else Path("exports") / run_id / "model.tar.gz"
        return store.export_model(run_id, handle.root / destination)
    if path is None:
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Specify an explicit path for this table")
        format = format or store.get_plan(run_id)["options"]["outputs"].get(
            "table_format", "parquet"
        )
        path = Path("exports") / run_id / f"{name}.{format}"
    return store.export_table(run_id, name, handle.root / path, format=format)


def load(uri, *, project=None, isolated=False, cache_dir=None, read_object=None):
    """Resolve a trusted model and load in this environment or a private worker."""
    archive = (
        uri
        if isinstance(uri, _VerifiedArchive)
        else resolve_archive(uri, _project(project), read_object=read_object)
    )
    return load_verified(archive, isolated=isolated, cache_dir=cache_dir)


__all__ = [
    "components",
    "export",
    "get_run",
    "inspect_run",
    "load",
    "project",
    "resolve",
    "run",
    "validate",
]

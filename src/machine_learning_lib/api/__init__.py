"""Shared local application functions for Python, CLI and project handles."""

import json
from dataclasses import fields
from pathlib import Path

from pydantic import TypeAdapter

from ..artifacts.archive import _VerifiedArchive
from ..backends.local import dispatch
from ..config import Project, open_project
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
        source=_source(handle, source, read_object),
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
        source=_source(handle, source, read_object),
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

"""Inspect and export saved runs and load verified predictors."""

from dataclasses import asdict, fields
from pathlib import Path

from ..artifacts.archive import _VerifiedArchive
from ..config.packages import is_package_name
from ..runtime import load_verified
from ..tracking import lookup_run
from ..types import RunResult
from .locations import model_location, resolve_archive, result_store
from .projects import _project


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
    if result.headline is not None:
        body["headline"] = asdict(result.headline)
    return body


def inspect_run(run_id, *, project=None) -> dict:
    store = result_store(_project(project))
    return {
        **lookup_run(store, run_id),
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
    """Load a trusted model in this environment or in a private worker.

    Use ../folder/<run ID> for a run that belongs to the project in that folder, or
    s3://.../runs/<run ID>/model.tar.gz for a SageMaker run in the project's own bucket.
    The name of a package that ml package saved in the project opens that package.
    """
    archive = uri
    if not isinstance(uri, _VerifiedArchive):
        handle = _project(project)
        if is_package_name(uri) and result_store(handle).has_package(uri):
            from .packages import open_package

            return open_package(uri, handle, isolated=isolated, cache_dir=cache_dir)
        # The project that owns the run decides whether its digest is trusted.
        location, owner = model_location(uri, handle)
        archive = resolve_archive(location, owner, read_object=read_object)
    return load_verified(archive, isolated=isolated, cache_dir=cache_dir)

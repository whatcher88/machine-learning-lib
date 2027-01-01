"""Enter the leaderboard of a folder with a saved package, or with one saved model."""

from urllib.parse import urlsplit

from ..backends.entries import SavedEntry
from ..backends.local import dispatch
from ..config import ConfigError
from ..config.packages import FOLDER, is_package_name, read_package_file
from ..runtime.package import read_join
from ..types import RunResult
from .locations import model_location, resolve_archive, result_store
from .packages import run_of, saved_package
from .projects import _project


def _same_as_file(project, file, body) -> bool:
    """Tell whether a package file still says what its saved version says. No model is read."""
    if list(file.models) != [model["name"] for model in body["models"]]:
        return False
    try:
        formula, parameters = read_join(tuple(file.models), file.join)
    except ValueError:
        return False
    if {"formula": formula.source, "parameters": parameters} != body["join"]:
        return False
    for reference, model in zip(file.models.values(), body["models"], strict=True):
        location, owner = model_location(reference, project)
        named = (owner.marker.project_name, run_of(location))
        if named != (model["project"], model["run"]):
            return False
    return True


def _package_entry(name: str, project) -> SavedEntry:
    try:
        version, digest, body, archives = saved_package(name, project)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    path = project.root / FOLDER / f"{name}.yaml"
    # The saved package stands on its own, so a missing file is fine.
    if path.is_file() and not _same_as_file(project, read_package_file(project, name), body):
        raise ConfigError(
            f"{path} changed since version {version} of the package was saved. "
            f"Run ml package {name}, then evaluate it"
        )
    models = [
        {key: model[key] for key in ("name", "sha256", "project", "run")}
        for model in body["models"]
    ]
    description = {
        "kind": "package",
        "name": name,
        "version": version,
        "sha256": digest,
        "models": models,
        "join": body["join"],
    }
    return SavedEntry(description, {m["sha256"]: archives[m["name"]] for m in models})


def _model_entry(name: str, location: str, owner, read_object) -> SavedEntry:
    try:
        archive = resolve_archive(location, owner, read_object=read_object)
    except (KeyError, OSError, ValueError) as exc:
        raise ConfigError(
            f"{name!r} is not a saved model that this project can open: {exc}"
        ) from exc
    run = urlsplit(location).path.split("/")[1]
    model = {
        "name": None,
        "sha256": archive.sha256,
        "project": owner.marker.project_name,
        "run": run,
    }
    description = {
        "kind": "model",
        # The folder of the project that owns the run, as the leaderboard shows it.
        "name": f"{owner.root.name}/{run}",
        "version": None,
        "sha256": archive.sha256,
        "models": [model],
        "join": None,
    }
    return SavedEntry(description, {archive.sha256: archive})


def saved_entry(name: str, project, *, read_object=None) -> SavedEntry:
    """Find the saved package of this folder, or the one saved model, that a name means."""
    if is_package_name(name):
        if result_store(project).has_package(name):
            return _package_entry(name, project)
        path = project.root / FOLDER / f"{name}.yaml"
        if path.is_file():
            raise ConfigError(f"{path} is not saved yet. Run ml package {name} first")
    elif isinstance(name, str):
        location, owner = model_location(name, project)
        # Only FOLDER/RUN is read as a run. A file or an address is not an entry.
        if location != name:
            return _model_entry(name, location, owner, read_object)
    raise ConfigError(
        "Expected the name of a saved package of this folder, or FOLDER/RUN for one saved "
        f"model. Got {name!r}"
    )


def evaluate(
    entry: str,
    *,
    project=None,
    score_on="test",
    profile=None,
    request_id=None,
    retry_failed=False,
    tracker=None,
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
    read_object=None,
) -> RunResult:
    """Forecast the dataset of the folder's leaderboard with a saved entry, and enter it.

    The entry is the name of a saved package of the folder, or FOLDER/RUN for one saved
    model. The leaderboard scores it as it scores every entry. Nothing is trained.
    """
    handle = _project(project)
    return dispatch(
        handle,
        "run",
        task="evaluate",
        profile=profile,
        request_id=request_id,
        retry_failed=retry_failed,
        tracker=tracker,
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
        entry=saved_entry(entry, handle, read_object=read_object),
        score_on=score_on,
    )

"""Enter the leaderboard of a folder with a saved package, or with one saved model."""

from ..backends.entries import SavedEntry
from ..backends.local import dispatch
from ..config import ConfigError
from ..config.packages import FOLDER, is_package_name, read_package_file
from ..runtime.package import read_join
from ..types import RunResult
from .locations import archive_digest, model_location, resolve_archive, result_store
from .packages import run_of, saved_package
from .projects import _project


def _difference(project, file, body, read_object) -> str | None:
    """Say how a package file differs from its saved version, or None. No model is opened."""
    saved = [model["name"] for model in body["models"]]
    if list(file.models) != saved:
        return f"its models are {list(file.models)}, and the saved ones are {saved}"
    try:
        formula, parameters = read_join(tuple(file.models), file.join)
    except ValueError as exc:
        return f"its join cannot be read: {exc}"
    if {"formula": formula.source, "parameters": parameters} != body["join"]:
        return f"its join is not the saved one, {body['join']['formula']!r}"
    for (name, reference), model in zip(file.models.items(), body["models"], strict=True):
        location, owner = model_location(reference, project)
        run = run_of(location)
        if (owner.marker.project_name, run) != (model["project"], model["run"]):
            was = f"the run {model['run']} of {model['project']}" if model["run"] else "a file"
            return f"the model {name!r} is named {reference!r}, and the saved one is {was}"
        if run is not None:
            continue
        # A file or an address can hold another model than before, so its bytes decide.
        try:
            now = archive_digest(location, owner, read_object=read_object)
        except Exception as exc:  # noqa: BLE001 - a model that cannot be read proves nothing
            return f"the model {name!r} cannot be read at {reference!r}: {exc}"
        if now != model["sha256"]:
            return f"the model {name!r} at {reference!r} is not the saved one"
    return None


def _package_entry(name: str, project, read_object) -> SavedEntry:
    try:
        version, digest, body, archives = saved_package(name, project)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    path = project.root / FOLDER / f"{name}.yaml"
    # The saved package stands on its own, so a missing file is fine.
    if path.is_file():
        file = read_package_file(project, name)
        if reason := _difference(project, file, body, read_object):
            raise ConfigError(
                f"{path} changed since version {version} of the package was saved: {reason}. "
                f"Run ml package {name}, then evaluate it. To score the saved version "
                "instead, put the file back as it was, or move it away"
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
    run = run_of(location)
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
            return _package_entry(name, project, read_object)
        path = project.root / FOLDER / f"{name}.yaml"
        if path.is_file():
            raise ConfigError(f"{path} is not saved yet. Run ml package {name} first")
    elif isinstance(name, str):
        location, owner = model_location(name, project)
        # Only FOLDER/RUN is read as a run. A file or an address is not an entry.
        if location != name:
            return _model_entry(name, location, owner, read_object)
    raise ConfigError(
        "Expected the name of a saved package of this folder, or the path of a folder and a "
        "run for one saved model, such as ../weekly/RUN_ID, or ./RUN_ID for a run of this "
        f"folder. Got {name!r}"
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

    The entry is the name of a saved package of the folder, or the path of a folder and a
    run for one saved model, such as ../weekly/RUN_ID. The leaderboard scores it as it
    scores every entry. Nothing is trained. read_object reads the models that a package
    file names by an S3 address.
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

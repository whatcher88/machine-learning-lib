"""Locate the project marker and open its component registry."""

import os
from dataclasses import dataclass
from pathlib import Path

from ..registry import Registry
from ..types import ResolvedRequest
from ._schema import Marker, Models, Results, Tracking
from ._yaml import ConfigError, Document, read_yaml
from .project import Project


def _shared(folder: Path) -> tuple[Path, dict]:
    """Return the settings file above a folder with the models that it lists."""
    path = folder.parent / "mlproject.yaml"
    models = read_yaml(path)[0].get("models") if path.is_file() else None
    return path, models if isinstance(models, dict) else {}


def find_marker(folder: Path) -> Path | None:
    """Return the settings of a project folder: its own file, or the shared one above it."""
    own = folder / "mlproject.yaml"
    if own.is_file():
        return own
    path, models = _shared(folder)
    return path if folder.name in models and folder.is_dir() else None


def discover_project(project: str | Path | None = None, *, start: Path | None = None) -> Path:
    """Return a marker directory. Never implicitly select a descendant."""
    selected = project if project is not None else os.environ.get("ML_PROJECT")
    if selected is not None:
        path = Path(selected).expanduser().resolve()
        if path.name == "mlproject.yaml":
            path = path.parent
        if not find_marker(path):
            shared, models = _shared(path)
            hint = f", or one of the models {sorted(models)} in {shared}" if models else ""
            raise ConfigError(f"expected project marker at {path / 'mlproject.yaml'}{hint}")
        return path

    cwd = (start or Path.cwd()).resolve()
    for root in (cwd, *cwd.parents):
        if find_marker(root):
            return root
    candidates = sorted(str(p.parent) for p in cwd.rglob("mlproject.yaml") if p.is_file())
    raise ConfigError(
        f"no mlproject.yaml above {cwd}, select a project explicitly. Candidates: {candidates}"
    )


def _model_settings(marker: Path, data: dict, root: Path) -> Marker:
    """Combine the shared settings with the name and S3 folder of one model."""
    models = Document(marker, {"models": data.pop("models")}).validate(Models).models
    if root == marker.parent:
        raise ConfigError(f"{marker}: select the folder of one model: {sorted(models)}")
    for key in ("project_name", "components"):
        if key in data:
            raise ConfigError(f"{marker}: {key} is not supported next to models")
    model = models[root.name]
    data["project_name"] = model.project_name
    config = Document(marker, data).validate(Marker)
    if model.s3_folder:
        for profile in config.profiles.values():
            if profile.backend == "sagemaker":
                profile.s3_prefix = f"{profile.s3_prefix.rstrip('/')}/{model.s3_folder}"
    return config


def open_project(project: str | Path | None = None) -> Project:
    root = discover_project(project)
    marker = find_marker(root)
    data, _ = read_yaml(marker)
    if "models" in data:
        config = _model_settings(marker, data, root)
    else:
        config = Document(marker, data).validate(Marker)
    package = config.components.package if config.components else None
    return Project(root, config, Registry(package), marker.parent)


@dataclass(frozen=True)
class Tracked:
    """The W&B project of a settings file, which several models can share."""

    entity: str | None
    name: str
    folder: Path  # Holds the local results and stays out of Git.
    # The file of each leaderboard. A shared file is found by the name of the leaderboard.
    # The file of a model folder is found by the project name of that model and the name.
    rules: dict[str | tuple[str, str], dict]


def tracked_project(project: str | Path | None = None) -> Tracked:
    """Read the tracking section without choosing one of the models that share it."""
    root = discover_project(project)
    marker = find_marker(root)
    data, _ = read_yaml(marker)
    if not data.get("tracking"):
        raise ConfigError(f"{marker}: add a tracking section or name a W&B project")
    document = Document(marker, data)
    tracking = document.validate(Tracking, key="tracking")
    results = document.validate(Results, key="results")
    boards = marker.parent / data.get("leaderboards", "leaderboards")
    shared = [read_yaml(path)[0] for path in sorted(boards.glob("*.yaml"))]
    rules = {rule["name"]: rule for rule in shared if "name" in rule}
    models = data.get("models")
    if isinstance(models, dict):
        owners = {
            marker.parent / folder: model.get("project_name")
            for folder, model in models.items()
            if isinstance(model, dict)
        }
    else:
        owners = {root: data.get("project_name")}
    for folder, owner in owners.items():
        path = folder / "leaderboard.yaml"
        rule = read_yaml(path)[0] if path.is_file() else {}
        if "name" in rule:
            rules[owner, rule["name"]] = rule
    name, folder = tracking.project, (marker.parent / results.path).parent
    if not name:
        # A model with its own W&B project also gets its own page, next to its results.
        model = open_project(project)
        name, folder = model.marker.project_name, model.results_path.parent
    return Tracked(tracking.entity, name, folder, rules)


def resolve(
    model: str,
    *,
    project: str | Path | None = None,
    request_id: str | None = None,
    task: str = "train",
    profile: str | None = None,
) -> ResolvedRequest:
    return open_project(project).resolve(model, request_id=request_id, task=task, profile=profile)

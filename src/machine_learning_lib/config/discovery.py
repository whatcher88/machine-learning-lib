"""Locate the project marker and open its component registry."""

import os
from pathlib import Path

from ..registry import Registry
from ..types import ResolvedRequest
from ._schema import Marker
from ._yaml import ConfigError, Document, read_yaml
from .project import Project


def discover_project(project: str | Path | None = None, *, start: Path | None = None) -> Path:
    """Return a marker directory. Never implicitly select a descendant."""
    selected = project if project is not None else os.environ.get("ML_PROJECT")
    if selected is not None:
        path = Path(selected).expanduser().resolve()
        marker = path if path.name == "mlproject.yaml" else path / "mlproject.yaml"
        if not marker.is_file():
            raise ConfigError(f"expected project marker at {marker}")
        return marker.parent

    cwd = (start or Path.cwd()).resolve()
    for root in (cwd, *cwd.parents):
        if (root / "mlproject.yaml").is_file():
            return root
    candidates = sorted(str(p.parent) for p in cwd.rglob("mlproject.yaml") if p.is_file())
    raise ConfigError(
        f"no mlproject.yaml above {cwd}, select a project explicitly. Candidates: {candidates}"
    )


def open_project(project: str | Path | None = None) -> Project:
    root = discover_project(project)
    marker = root / "mlproject.yaml"
    data, _ = read_yaml(marker)
    config = Document(marker, data).validate(Marker)
    package = config.components.package if config.components else None
    return Project(root, config, Registry(package))


def resolve(
    model: str,
    *,
    project: str | Path | None = None,
    request_id: str | None = None,
    task: str = "train",
    profile: str | None = None,
) -> ResolvedRequest:
    return open_project(project).resolve(model, request_id=request_id, task=task, profile=profile)

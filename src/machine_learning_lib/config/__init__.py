"""Project-bound resolution with no execution, storage, or environment mutation."""

from ._identity import Resolution
from ._yaml import ConfigError
from .discovery import discover_project, open_project, resolve
from .project import Project

__all__ = ["ConfigError", "Project", "Resolution", "discover_project", "open_project", "resolve"]

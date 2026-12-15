"""Open a project and discover its components."""

from ..backends.local import dispatch
from ..config import Project, open_project


def _project(value) -> Project:
    return value if isinstance(value, Project) else open_project(value)


def project(path=None) -> Project:
    return _project(path)


def components(kind=None, *, project=None, cache_dir=None) -> list[dict]:
    return dispatch(_project(project), "components", kind=kind, cache_dir=cache_dir)

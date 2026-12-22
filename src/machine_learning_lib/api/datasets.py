"""Run a project's dataset.py and save the rows that it returns."""

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from types import ModuleType

from ..config import ConfigError, Project
from ..data.saved import DATABASE, count_rows, save_rows


@contextmanager
def selected_project(project: Project) -> Iterator[None]:
    """Let ml.load() in dataset.py resolve paths such as ../folder/<run ID> from here."""
    previous = os.environ.get("ML_PROJECT")
    os.environ["ML_PROJECT"] = str(project.root)
    try:
        yield
    finally:
        if previous is None:
            del os.environ["ML_PROJECT"]
        else:
            os.environ["ML_PROJECT"] = previous


def load_prepare(project: Project) -> tuple[Callable, str]:
    """Return prepare() with the exact text that defined it."""
    path = project.root / "dataset.py"
    script = path.read_text(encoding="utf-8") if path.is_file() else ""
    module = ModuleType("dataset")
    module.__file__ = str(path)
    with selected_project(project):
        exec(compile(script, str(path), "exec", dont_inherit=True), vars(module))
    if not callable(prepare := getattr(module, "prepare", None)):
        raise ConfigError(f"Expected {path} with a function prepare()")
    return prepare, script


def prepare_dataset(
    project: Project, prepare: Callable, script: str, parameters: Mapping
) -> dict:
    """Run prepare() with these parameters and return the ID of the saved rows."""
    with selected_project(project):
        rows = prepare(**parameters)
    path = project.root / DATABASE
    dataset_id = save_rows(path, rows, parameters=parameters, script=script)
    return {
        "dataset_id": dataset_id,
        "rows": count_rows(path, dataset_id),
        "parameters": dict(parameters),
    }

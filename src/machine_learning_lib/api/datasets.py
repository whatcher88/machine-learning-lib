"""Run a project's dataset.py and save the rows that it returns."""

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from types import ModuleType

from ..config import ConfigError, Project
from ..data.saved import PARTITIONS, check_rows, save_rows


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


def _bucket(project: Project):
    """Open the folder that the project's SageMaker jobs also use, if it has one."""
    from ..backends.cloud import aws

    profiles = [p for p in project.marker.profiles.values() if p.backend == "sagemaker"]
    if not profiles:
        return None
    if len({(p.region, p.s3_prefix) for p in profiles}) > 1:
        raise ConfigError("Expected the same s3_prefix in every SageMaker profile")
    profile = profiles[0]
    clients = aws.session(profile.region)
    return aws.storage(clients, profile, aws.account_id(clients, profile))


def prepare_dataset(
    project: Project, prepare: Callable, script: str, parameters: Mapping
) -> dict:
    """Run prepare(), save its rows and return the source to put in a config."""
    store = _bucket(project)  # Without access, fail before a long preparation.
    with selected_project(project):
        rows = check_rows(prepare(**parameters))
    source = save_rows(
        rows, parameters=parameters, script=script, root=project.root, store=store
    )
    counts = rows["partition"].value_counts()
    return {
        "source": source,
        "rows": {name: int(counts[name]) for name in PARTITIONS if name in counts},
        "parameters": dict(parameters),
    }

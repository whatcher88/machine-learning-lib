"""Package files: which saved models to join, and how. They name no data, trainer or task."""

import re
from dataclasses import dataclass
from pathlib import Path

from ._yaml import ConfigError, read_yaml

FOLDER = "packages"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# A name with one of these endings is a file, so load never reads it as a package.
_FILE_ENDINGS = (".yaml", ".yml", ".json", ".gz", ".tar")


@dataclass(frozen=True)
class PackageFile:
    name: str
    path: Path
    models: dict[str, str]
    join: str | dict | None


def is_package_name(name: object) -> bool:
    """One word, with no folder, no scheme and no file ending."""
    return (
        isinstance(name, str)
        and _NAME.fullmatch(name) is not None
        and not name.endswith(_FILE_ENDINGS)
    )


def package_names(project) -> list[str]:
    folder = project.root / FOLDER
    return sorted(path.stem for path in folder.glob("*.yaml")) if folder.is_dir() else []


def read_package_file(project, name: str) -> PackageFile:
    """Read packages/NAME.yaml of the project and check its shape. No model is opened."""
    if not is_package_name(name):
        raise ConfigError(
            f"Expected the name of a package: one word, with no folder and no .yaml. Got {name!r}"
        )
    path = project.root / FOLDER / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(
            f"No package file {path}. The packages of this project are {package_names(project)}"
        )
    data, _ = read_yaml(path)

    def wrong(message: str) -> ConfigError:
        return ConfigError(f"{path}: {message}")

    if unknown := sorted(set(data) - {"models", "join"}):
        raise wrong(f"a package file has only models and join, not {unknown}")
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise wrong("models must name at least one saved model")
    for model, reference in models.items():
        if not isinstance(reference, str) or not reference.strip():
            raise wrong(f"the model {model!r} must be a reference to a saved model")
    join = data.get("join")
    if isinstance(join, dict):
        if unknown := sorted(set(join) - {"formula", "parameters"}):
            raise wrong(f"join has only formula and parameters, not {unknown}")
        if not isinstance(join.get("formula"), str):
            raise wrong("join needs a formula")
        if not isinstance(join.get("parameters", {}), dict):
            raise wrong("the parameters of join must be names with their numbers")
    elif join is not None and not isinstance(join, str):
        raise wrong(f"join must be a formula, or a formula with parameters, got {join!r}")
    return PackageFile(name, path, dict(models), join)

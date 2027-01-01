"""Save a package from its file, and open a saved package again by its name."""

import json
from dataclasses import dataclass
from hashlib import sha256
from urllib.parse import urlsplit

from ..artifacts import verify_archive
from ..backends.entries import open_models
from ..config import ConfigError
from ..config.packages import read_package_file
from ..runtime.package import Package, read_join
from .locations import model_location, resolve_archive, result_store
from .projects import _project


@dataclass(frozen=True)
class SavedPackage:
    """What ml package saved: the version, and the fingerprint of the package and of each model."""

    name: str
    version: int
    sha256: str
    created: bool
    models: tuple[dict, ...]
    join: dict


def run_of(location) -> str | None:
    """The run that a resolved reference names, or None for a file."""
    is_run = isinstance(location, str) and location.startswith("duckdb:")
    return urlsplit(location).path.split("/")[1] if is_run else None


def package(
    name: str, *, project=None, isolated: bool = True, cache_dir=None, read_object=None
) -> SavedPackage:
    """Save packages/NAME.yaml of the project with a copy of each model it names.

    Every model is opened once before anything is written, so a package that cannot
    open is never saved. An unchanged file adds no version.
    """
    handle = _project(project)
    file = read_package_file(handle, name)
    try:
        formula, parameters = read_join(tuple(file.models), file.join)
    except ValueError as exc:
        raise ConfigError(f"{file.path}: {exc}") from exc
    join = {"formula": formula.source, "parameters": parameters}
    archives, models = {}, []
    for model, reference in file.models.items():
        try:
            location, owner = model_location(reference, handle)
            archive = resolve_archive(location, owner, read_object=read_object)
        except (KeyError, OSError, ValueError) as exc:
            raise ConfigError(
                f"{file.path}: the model {model!r} is not a saved model that this project "
                f"can open. Its reference is {reference!r}: {exc}"
            ) from exc
        archives[model] = archive
        models.append(
            {
                "name": model,
                "sha256": archive.sha256,
                "size_bytes": len(archive.data),
                "project": owner.marker.project_name,
                "run": run_of(location),
            }
        )
    try:
        open_models(archives, join, isolated=isolated, cache_dir=cache_dir).close()
    except ValueError as exc:
        raise ConfigError(f"{file.path}: {exc}") from exc
    # The models are a list because their order is the order of the columns.
    document = json.dumps(
        {"schema_version": 1, "name": name, "models": models, "join": join},
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    version, digest, created = result_store(handle).save_package(
        name, document, {archive.sha256: archive.data for archive in archives.values()}
    )
    return SavedPackage(name, version, digest, created, tuple(models), join)


def saved_package(name: str, project) -> tuple[int, str, dict, dict]:
    """The newest saved version of a package.

    Return its number, the SHA-256 of its document, the document and the checked model
    of each name.
    """
    version, document, stored = result_store(project).read_package(name)
    body = json.loads(document)
    if body.get("schema_version") != 1 or body.get("name") != name:
        raise ValueError(f"The saved package {name!r} is not one this library can read")
    try:
        archives = {
            model["name"]: verify_archive(stored[model["sha256"]], trusted_sha256=model["sha256"])
            for model in body["models"]
        }
    except KeyError as exc:
        raise ValueError(f"The saved package {name!r} lacks the model {exc}") from exc
    return version, sha256(document).hexdigest(), body, archives


def open_package(name: str, project, *, isolated: bool = False, cache_dir=None) -> Package:
    """Open the newest saved version of a package from the copies it was saved with."""
    _, _, body, archives = saved_package(name, project)
    return open_models(archives, body["join"], isolated=isolated, cache_dir=cache_dir)

"""An entry of a leaderboard with no config: a saved package, or one saved model.

The parent process finds the entry and hands its models to the worker by their SHA-256.
The worker checks each model again before anything opens it.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..artifacts import verify_archive
from ..runtime import load_verified
from ..runtime.package import Package
from ..types import VerifiedArchive

FOLDER = "models"


@dataclass(frozen=True)
class SavedEntry:
    """What the plan and the result of a run keep of an entry, and its models by SHA-256."""

    description: dict
    archives: Mapping[str, VerifiedArchive]


def stage(work: Path, entry: SavedEntry) -> None:
    """Write the models of an entry where the worker reads them."""
    folder = work / FOLDER
    folder.mkdir()
    for digest, archive in entry.archives.items():
        (folder / f"{digest}.tar.gz").write_bytes(archive.data)


def staged(work: Path, description: Mapping) -> dict[str, VerifiedArchive]:
    """Read the models of an entry by SHA-256 and check each one."""
    digests = dict.fromkeys(model["sha256"] for model in description["models"])
    return {
        digest: verify_archive(
            (work / FOLDER / f"{digest}.tar.gz").read_bytes(), trusted_sha256=digest
        )
        for digest in digests
    }


def model_schemas(archives: Mapping[str, VerifiedArchive]) -> dict[str, dict]:
    """The schema.json of each model, by SHA-256."""
    return {
        digest: json.loads(archive.read_bytes("schema.json"))
        for digest, archive in archives.items()
    }


def open_models(archives: Mapping, join, *, isolated: bool, cache_dir: Path | None) -> Package:
    """Open every model, in the order given, as one package that closes them."""
    opened = {}
    try:
        for name, archive in archives.items():
            opened[name] = load_verified(archive, isolated=isolated, cache_dir=cache_dir)
        return Package(models=opened, join=join, close_models=True)
    except BaseException:
        for model in opened.values():
            model.close()
        raise


def open_entry(description: Mapping, archives: Mapping[str, VerifiedArchive], *, cache_dir: Path):
    """Open what forecasts for an entry, each model in its own process. Close it after use."""
    if description["kind"] == "package":
        by_name = {model["name"]: archives[model["sha256"]] for model in description["models"]}
        return open_models(by_name, description["join"], isolated=True, cache_dir=cache_dir)
    return load_verified(archives[description["sha256"]], isolated=True, cache_dir=cache_dir)

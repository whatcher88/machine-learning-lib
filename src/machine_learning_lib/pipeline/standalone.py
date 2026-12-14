"""Standalone files use the managed pipeline format and current runtime checks."""

from hashlib import sha256
from os import PathLike
from pathlib import Path

from ..registry import Registry
from .base import BasePipeline
from .factory import components
from .factory import load_pipeline as restore_pipeline
from .state import _stages, archive_metadata
from .state import save_pipeline as write_state


def save_pipeline(pipeline: BasePipeline, path: str | PathLike[str]) -> str:
    """Save a built-in pipeline and return a digest to retain independently."""
    from ..artifacts import ArchiveWriter
    from ..runtime import environment_lock

    metadata = archive_metadata(pipeline)
    catalog = Registry()
    stages = dict(_stages(pipeline))
    extras = set()
    for key, kind, item in components(pipeline.spec):
        cls = type(stages[key])
        # Require the actual exported class. A local subclass or matching name
        # cannot stand in for code from an installed, locked distribution.
        if not any(entry.symbol is cls for entry in catalog.components(kind)):
            raise ValueError(
                f"Cannot save custom {kind} {cls.__qualname__} in a standalone pipeline. "
                "Use a managed project run with the component exported in its retained wheel."
            )
        entry = catalog.lookup(kind, item.name, problem=pipeline.problem)
        if entry.symbol is not cls:
            raise ValueError(f"Unexpected implementation for {item.name}")
        if dependency := entry.options.get("dependency"):
            extras.add(dependency)
    writer = ArchiveWriter()
    write_state(pipeline, writer)
    data = writer.finish(
        components_package=None,
        wheel=None,
        environment_lock=environment_lock(extras=tuple(sorted(extras))),
        **metadata,
    )
    Path(path).write_bytes(data)
    return sha256(data).hexdigest()


def load_pipeline(path: str | PathLike[str], *, trusted_sha256: str) -> BasePipeline:
    """Verify the external identity, archive and active runtime before restoring any stages."""
    from ..artifacts import verify_archive
    from ..runtime import assert_runtime

    archive = verify_archive(Path(path).read_bytes(), trusted_sha256=trusted_sha256)
    if archive.manifest["wheel"] is not None:
        raise ValueError("Use project.load for an archive with a retained project wheel")
    assert_runtime(archive.read_bytes("environment.lock"))
    return restore_pipeline(archive)

"""Saved packages, kept in the artifact tables that the store already has.

A package has no run. Its rows use run IDs that start with package/NAME/VERSION, which
no run has, so a reader that goes through a run never sees them, and the store keeps
its version. The row of a model has the key model, as the model of a run has, so that
a library from before packages also finds bytes that are already stored.
"""

from collections.abc import Mapping
from hashlib import sha256

from . import _artifacts

_ORIGIN = "package"


def _run_id(name: str, version: int | str = "", model: str | None = None) -> str:
    """The document of a version, or with model one of its archives."""
    return f"package/{name}/{version}" + ("" if model is None else f"/{model}")


def newest(db, name: str) -> tuple[int, str, int, int] | None:
    """The newest version of a package: its number, and where its document is."""
    rows = db.execute(
        """
        SELECT run_id, sha256, size_bytes, chunk_count FROM artifacts
        WHERE output_key = 'package' AND starts_with(run_id, ?)
    """,
        [_run_id(name)],
    ).fetchall()
    return max(
        ((int(run_id.rsplit("/", 1)[1]), *where) for run_id, *where in rows), default=None
    )


def save(
    db, name: str, document: bytes, archives: Mapping[str, bytes], chunk_size: int
) -> tuple[int, str, bool]:
    for digest, data in archives.items():
        if sha256(data).hexdigest() != digest:
            raise ValueError(
                f"A model of the package {name!r} does not have the fingerprint it is saved under"
            )
    digest = sha256(document).hexdigest()
    latest = newest(db, name)
    if latest and latest[1] == digest:
        return latest[0], digest, False
    version = latest[0] + 1 if latest else 1
    outputs = [(_run_id(name, version), "package", "json", digest, document)]
    outputs += [
        (_run_id(name, version, key), "model", "tar.gz", key, data)
        for key, data in archives.items()
    ]
    for run_id, key, kind, fingerprint, data in outputs:
        count = _artifacts.write_archive(db, data, fingerprint, chunk_size)
        db.execute(
            "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?)",
            [run_id, key, kind, fingerprint, len(data), count, _ORIGIN],
        )
    return version, digest, True


def read(db, name: str) -> tuple[int, bytes, dict[str, bytes]]:
    latest = newest(db, name)
    if latest is None:
        raise KeyError(f"No saved package {name!r}")
    version, *where = latest
    document = b"".join(_artifacts._chunks(db, *where))
    rows = db.execute(
        """
        SELECT sha256, size_bytes, chunk_count FROM artifacts
        WHERE output_key = 'model' AND starts_with(run_id, ?)
    """,
        [_run_id(name, version, "")],
    ).fetchall()
    return version, document, {row[0]: b"".join(_artifacts._chunks(db, *row)) for row in rows}

"""Store immutable model bytes by content digest, without invoking model code."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile


def _chunks(db, digest: str, size: int, count: int) -> Iterator[bytes]:
    checksum = sha256()
    offset = 0
    position = 0
    rows = db.execute(
        "SELECT chunk_no, payload FROM artifact_chunks WHERE sha256=? ORDER BY chunk_no",
        [digest],
    )
    while row := rows.fetchone():
        number, payload = row
        if number != position or not payload:
            raise ValueError("Corrupt archive chunk sequence")
        position += 1
        offset += len(payload)
        checksum.update(payload)
        yield payload
    if position != count or offset != size or checksum.hexdigest() != digest:
        raise ValueError("Corrupt archive length, count or checksum")


def read_archive(db, run_id: str) -> bytes:
    metadata = db.execute(
        """
        SELECT sha256, size_bytes, chunk_count FROM artifacts
        WHERE run_id=? AND output_key='model'
    """,
        [run_id],
    ).fetchone()
    if not metadata:
        raise KeyError(f"No model archive for run {run_id!r}")
    return b"".join(_chunks(db, *metadata))


def write_archive(db, data: bytes, digest: str, chunk_size: int) -> int:
    # The bytes of a model can already be there through a run or through a saved package.
    existing = db.execute(
        """
        SELECT size_bytes, chunk_count FROM artifacts
        WHERE sha256=? AND (output_key='model' OR origin='package') LIMIT 1
    """,
        [digest],
    ).fetchone()
    if existing:
        for _ in _chunks(db, digest, *existing):
            pass
        return existing[1]
    count = 0
    for offset in range(0, len(data), chunk_size):
        db.execute(
            "INSERT INTO artifact_chunks VALUES (?, ?, ?)",
            [digest, count, data[offset : offset + chunk_size]],
        )
        count += 1
    return count


@contextmanager
def export_destination(path: Path):
    """Publish a complete export atomically without overwriting an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as stream:
        yield stream
        stream.flush()
        link(stream.name, path)

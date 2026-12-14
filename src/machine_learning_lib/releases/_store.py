"""Local, create-only release approvals, independent of the experiment database."""

import json
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time_ns
from typing import Annotated
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

_ID = r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$"
_REPOSITORY = r"[a-z0-9][a-z0-9.-]*(?::[0-9]+)?(?:/[a-z0-9][a-z0-9._-]*)+"
_Identifier = Annotated[str, Field(pattern=_ID)]


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ModelReference(_Manifest):
    uri: Annotated[str, Field(min_length=1)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ReleaseManifest(_Manifest):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    release_id: _Identifier
    run_id: _Identifier
    model: ModelReference
    runtime_image: Annotated[str, Field(pattern=rf"^{_REPOSITORY}@sha256:[0-9a-f]{{64}}$")]


@dataclass(frozen=True)
class RuntimeImage:
    """A local representation of a pinned runtime, for an offline rehearsal."""

    repository: str
    manifest: bytes

    @classmethod
    def for_lock(cls, repository: str, lock: bytes, *, build_id: str = "local"):
        descriptor = {
            "schema_version": 1,
            "build_id": build_id,
            "lock_sha256": sha256(lock).hexdigest(),
        }
        return cls(repository, _encode(descriptor))

    @property
    def reference(self) -> str:
        return f"{self.repository}@sha256:{sha256(self.manifest).hexdigest()}"

    def check(self, approved: str, lock: bytes) -> None:
        if self.reference != approved:
            raise ValueError("Runtime image digest differs from the release approval")
        descriptor = json.loads(self.manifest)
        if descriptor.get("schema_version") != 1 or not descriptor.get("build_id"):
            raise ValueError("Invalid runtime image descriptor")
        if descriptor.get("lock_sha256") != sha256(lock).hexdigest():
            raise ValueError("Runtime image does not match the archive environment lock")


def _encode(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _publish(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        os.fchmod(stream.fileno(), 0o444)
        os.link(stream.name, path)


class ReleaseStore:
    """The application owner controls write access to this trusted directory."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _path(self, release_id: str) -> Path:
        if not re.fullmatch(_ID, release_id):
            raise ValueError("Expected a valid release ID")
        return self.root / "releases" / f"{release_id}.json"

    def approve(self, manifest: dict) -> str:
        """Create an immutable approval or confirm an identical prior approval."""
        release = ReleaseManifest.model_validate(manifest)
        path = self._path(release.release_id)
        payload = _encode(release.model_dump())
        try:
            _publish(path, payload)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Release {release.release_id!r} is immutable") from None
        return release.release_id

    def get(self, release_id: str) -> ReleaseManifest:
        try:
            release = ReleaseManifest.model_validate_json(self._path(release_id).read_bytes())
        except FileNotFoundError:
            raise KeyError(f"Unknown release {release_id!r}") from None
        if release.release_id != release_id:
            raise ValueError("Approval is for a different release ID")
        return release

    def record(self, receipt: dict) -> None:
        release_id = self.get(receipt["release_id"]).release_id
        directory = self.root / "verifications" / release_id
        stamp = time_ns()
        _publish(directory / f"{stamp}-{uuid4().hex}.json", _encode({**receipt, "time_ns": stamp}))

    def verifications(self, release_id: str) -> list[dict]:
        self.get(release_id)
        directory = self.root / "verifications" / release_id
        return [json.loads(path.read_bytes()) for path in sorted(directory.glob("*.json"))]

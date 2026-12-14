"""Version 1 model.tar.gz. All model state stays opaque until verification."""

import gzip
import json
import re
import tarfile
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from types import MappingProxyType

from packaging.utils import canonicalize_name
from packaging.version import Version

from ..types import VerifiedArchive
from .wheel import ConsumerWheel, check_package, check_path, read_wheel

_RESERVED = {"manifest.json", "schema.json", "environment.lock", "packages", "assets"}


def _state_name(name: str) -> None:
    check_path(name)
    if name.split("/")[0] in _RESERVED:
        raise ValueError(f"Reserved state name: {name}")


def _json(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _object(data: bytes) -> dict:
    value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict) or not value:
        raise ValueError("Expected nonempty JSON object")
    return value


def _descriptor(data: bytes) -> dict[str, object]:
    return {"size_bytes": len(data), "sha256": sha256(data).hexdigest()}


def _check_lock(data: bytes, wheel: ConsumerWheel | None) -> None:
    """Validate pins here. Runtime checks them against its installed environment."""
    lock = _object(data)
    for key in ("python", "platform"):
        if not isinstance(lock.get(key), str) or not lock[key].strip():
            raise ValueError(f"Missing runtime {key}")
    Version(lock["python"])
    packages = lock.get("packages")
    if not isinstance(packages, dict) or "machine-learning-lib" not in packages:
        raise ValueError("Runtime lock must pin machine-learning-lib")
    for name, pin in packages.items():
        if name != canonicalize_name(name, validate=True):
            raise ValueError(f"Expected normalized dependency name: {name}")
        if wheel and name == canonicalize_name(wheel.distribution):
            raise ValueError("Consumer wheel must be separate from runtime lock")
        if (
            not isinstance(pin, dict) or not isinstance(pin.get("version"), str)
            or not isinstance(pin.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", pin["sha256"])
        ):
            raise ValueError(f"Invalid runtime pin for {name}")
        Version(pin["version"])


def _check_symbols(symbols: object, wheel: ConsumerWheel | None) -> None:
    if not isinstance(symbols, list):
        raise TypeError("Expected a list of inference symbols")
    for symbol in symbols:
        if (
            not wheel or not isinstance(symbol, dict)
            or symbol.get("package_sha256") != wheel.sha256
        ):
            raise ValueError("Inference symbol requires its training wheel")
        for key in ("kind", "name", "module", "qualname"):
            if not isinstance(symbol.get(key), str) or not symbol[key]:
                raise ValueError(f"Invalid inference symbol {key}")
        check_package(symbol["module"])
        check_package(symbol["qualname"])
        if symbol["module"].split(".")[0] != wheel.package.split(".")[0]:
            raise ValueError("Inference symbol outside consumer package")


def _validate(manifest: dict, members: Mapping[str, bytes]) -> None:
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported archive schema version")
    if not isinstance(manifest.get("codec"), str) or not manifest["codec"]:
        raise ValueError("Missing model codec")
    if type(manifest.get("codec_version")) is not int or manifest["codec_version"] < 1:
        raise ValueError("Invalid model codec version")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != members.keys() - {"manifest.json"}:
        raise ValueError("Missing or undeclared archive members")
    for path, entry in files.items():
        check_path(path)
        if (
            not isinstance(entry, dict) or type(entry.get("size_bytes")) is not int
            or entry != _descriptor(members[path])
        ):
            raise ValueError(f"Size or digest mismatch: {path}")

    state = manifest.get("state")
    if not isinstance(state, list) or not state:
        raise ValueError("Missing model state")
    for name in state:
        _state_name(name)
    if len(set(state)) != len(state):
        raise ValueError("Duplicate model state")
    expected = {"schema.json", "environment.lock", *state}
    expected.update(path for path in files if path.startswith("assets/"))
    package = manifest["components_package"]
    descriptor = manifest["wheel"]
    wheel = None
    if package is not None:
        check_package(package)
        if not isinstance(descriptor, dict):
            raise ValueError("Missing training wheel")
        path = descriptor.get("path")
        if not isinstance(path, str) or path not in files or not path.startswith("packages/"):
            raise ValueError("Missing training wheel file")
        wheel = read_wheel(path.removeprefix("packages/"), members[path], package)
        if descriptor != wheel.descriptor():
            raise ValueError("Wheel metadata or digest mismatch")
        expected.add(path)
    elif descriptor is not None:
        raise ValueError("Unexpected wheel for built-in model")
    if expected != set(files):
        raise ValueError("Unexpected or missing archive member path")
    _check_symbols(manifest["components"], wheel)
    _object(members["schema.json"])
    _check_lock(members["environment.lock"], wheel)


class ArchiveWriter:
    """A ModelWriter for a single fitted model. Pass finish() bytes to ResultStore."""

    def __init__(self) -> None:
        self._state: dict[str, bytes] = {}

    def write_bytes(self, name: str, data: bytes) -> None:
        _state_name(name)
        if name in self._state:
            raise ValueError(f"Duplicate model state: {name}")
        if not isinstance(data, bytes):
            raise TypeError("Expected immutable model bytes")
        self._state[name] = data

    def finish(
        self, *, components_package: str | None, wheel: ConsumerWheel | None,
        codec: str, codec_version: int, schema: Mapping[str, object], environment_lock: bytes,
        components: Sequence[Mapping[str, str]] = (), assets: Mapping[str, bytes] | None = None,
    ) -> bytes:
        """Bundle the retained wheel and caller-supplied inference lock.

        Components are prediction-time consumer symbols with kind, name, module
        and qualname. Asset names are relative to assets/. The JSON lock contains
        python, platform and packages (normalized name to version and sha256),
        including machine-learning-lib. Preserve its original bytes for reuse.
        """
        members = {
            **self._state, "schema.json": _json(dict(schema)), "environment.lock": environment_lock,
        }
        for name, data in (assets or {}).items():
            check_path(name)
            members[f"assets/{name}"] = data
        if wheel is not None:
            members[wheel.path] = wheel.data
        if not all(isinstance(data, bytes) for data in members.values()):
            raise TypeError("Expected immutable archive members")
        manifest = {
            "schema_version": 1, "codec": codec, "codec_version": codec_version,
            "components_package": components_package,
            "wheel": wheel.descriptor() if wheel else None,
            "components": [
                dict(symbol, package_sha256=wheel.sha256 if wheel else None)
                for symbol in components
            ],
            "state": sorted(self._state),
            "files": {name: _descriptor(data) for name, data in members.items()},
        }
        _validate(manifest, members)
        members["manifest.json"] = _json(manifest)
        buffer = BytesIO()
        with (
            gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed,
            tarfile.open(fileobj=compressed, mode="w") as archive,
        ):
            for name, data in sorted(members.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, BytesIO(data))
        return buffer.getvalue()


@dataclass(frozen=True)
class _VerifiedArchive:
    data: bytes
    sha256: str
    _members: Mapping[str, bytes]

    @property
    def manifest(self) -> Mapping[str, object]:
        # A caller cannot change the metadata seen by a subsequent reader.
        return _object(self._members["manifest.json"])

    def read_bytes(self, name: str) -> bytes:
        return self._members[name]


def verify_archive(data: bytes, *, trusted_sha256: str) -> VerifiedArchive:
    """Require the digest from a trusted run or release before parsing any bytes."""
    if not isinstance(data, bytes) or sha256(data).hexdigest() != trusted_sha256:
        raise ValueError("Archive SHA-256 does not match trusted record")

    members = {}
    try:
        payload = gzip.decompress(data)
        with tarfile.open(fileobj=BytesIO(payload), mode="r:") as archive:
            for member in archive:
                check_path(member.name)
                if member.name in members:
                    raise ValueError(f"Duplicate archive member: {member.name}")
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
                    raise ValueError(f"Expected regular file: {member.name}")
                with archive.extractfile(member) as stream:
                    members[member.name] = stream.read()
            trailer = payload[archive.offset:]
            if len(trailer) < 2 * tarfile.BLOCKSIZE or any(trailer):
                raise ValueError("Invalid tar trailer")
        manifest = _object(members["manifest.json"])
        _validate(manifest, members)
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid model archive: {exc}") from exc
    return _VerifiedArchive(data, trusted_sha256, MappingProxyType(members))

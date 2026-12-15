"""Offline runtime identities computed from installed package contents."""

import json
import sys
import sysconfig
import tomllib
from dataclasses import dataclass
from email.parser import BytesParser
from functools import lru_cache
from hashlib import file_digest, sha256
from importlib import metadata
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from platform import python_version
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from ..artifacts import ConsumerWheel, read_wheel
from ..artifacts.archive import _check_lock

_LIBRARY = "machine-learning-lib"
_SOURCE = Path(__file__).resolve().parents[1]
# Installers generate these from local paths and installer state.
_GENERATED = {
    "RECORD",
    "INSTALLER",
    "REQUESTED",
    "direct_url.json",
    "uv_cache.json",
    "uv_build.json",
}


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@lru_cache(maxsize=65536)
def _hash(path: Path, change: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _digest(path: Path) -> str:
    stat = path.stat()
    return _hash(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@dataclass(frozen=True)
class Payload:
    """A regular distribution's importable files, excluding installer-specific paths."""

    name: str
    version: str
    files: dict[str, Path]
    metadata_dir: str

    def digest(self) -> str:
        # The editable and installed variants can have different build metadata.
        # Give the library code itself the same identity in either case.
        hashes = {
            key: _digest(path)
            for key, path in self.files.items()
            if self.name != _LIBRARY or key.startswith("machine_learning_lib/")
        }
        return sha256(_json(hashes)).hexdigest()


def _distribution(name: str) -> metadata.Distribution:
    try:
        return metadata.distribution(name)
    except metadata.PackageNotFoundError as exc:
        raise ValueError(f"Missing runtime dependency {name}") from exc


def _editable(dist: metadata.Distribution) -> bool:
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    return bool(origin.get("dir_info", {}).get("editable"))


def installed_payload(name: str, *, retained: Path | None = None) -> Payload:
    if retained is None:
        dist = _distribution(name)
    else:
        metadata_dirs = list(retained.glob("*.dist-info"))
        if len(metadata_dirs) != 1:
            raise ValueError(f"Incomplete retained distribution {name}")
        dist = metadata.Distribution.at(metadata_dirs[0])
        if not dist.name or canonicalize_name(dist.name) != name:
            raise ValueError(f"Wrong retained distribution for {name}")
    editable = _editable(dist)
    if editable and name != _LIBRARY:
        raise ValueError(f"Install a regular distribution for runtime dependency {name}")
    files = {}
    metadata_dir = None
    for entry in dist.files or ():
        if ".." in entry.parts or entry.is_absolute() or entry.suffix in (".pyc", ".pyo"):
            continue  # Skip console scripts outside site-packages and compiled caches.
        if entry.parts[0].endswith(".dist-info"):
            metadata_dir = entry.parts[0]
            if entry.name in _GENERATED:
                continue
        elif editable:
            continue  # Replace the editable pointer with actual source files below.
        files[str(entry)] = Path(entry.locate())
    if editable:
        for path in _SOURCE.rglob("*"):
            if (
                path.is_file()
                and "__pycache__" not in path.parts
                and path.suffix not in (".pyc", ".pyo")
                and not path.name.startswith(".")
            ):
                files[path.relative_to(_SOURCE.parent).as_posix()] = path
    if not files or not metadata_dir:
        raise ValueError(f"Runtime distribution {name} has no usable installed files")
    return Payload(name, dist.version, files, metadata_dir)


def _requirements(dist: metadata.Distribution) -> list[str]:
    if canonicalize_name(dist.name) == _LIBRARY and _editable(dist):
        project = _SOURCE.parents[1] / "pyproject.toml"
        spec = tomllib.loads(project.read_text(encoding="utf-8"))["project"]
        optional = [
            f"{item}; extra == '{group}'"
            for group, items in spec.get("optional-dependencies", {}).items()
            for item in items
        ]
        return [*spec["dependencies"], *optional]
    return dist.requires or []


def validate_wheel(wheel: ConsumerWheel) -> None:
    if read_wheel(wheel.filename, wheel.data, wheel.package) != wheel:
        raise ValueError("Consumer wheel differs from its recorded identity")


def _wheel_requirements(wheel: ConsumerWheel) -> list[str]:
    validate_wheel(wheel)
    with ZipFile(BytesIO(wheel.data)) as archive:
        metadata_file = next(f for f in archive.namelist() if f.endswith(".dist-info/METADATA"))
        return BytesParser().parsebytes(archive.read(metadata_file)).get_all("Requires-Dist", [])


def _host() -> dict:
    return {
        "python": python_version(),
        "platform": sysconfig.get_platform(),
        "abi": sys.implementation.cache_tag,
    }


def _dependency_names(wheel: ConsumerWheel | None, extras: tuple[str, ...] = ()) -> set[str]:
    pending = [(_LIBRARY, "")]
    if extras:
        pending.append((f"{_LIBRARY}[{','.join(extras)}]", ""))
    if wheel is not None:
        pending.extend((req, "") for req in _wheel_requirements(wheel))
    seen = set()
    packages = set()
    while pending:
        text, extra = pending.pop()
        req = Requirement(text)
        if req.marker and not req.marker.evaluate({"extra": extra}):
            continue
        name = canonicalize_name(req.name)
        dist = _distribution(name)
        if dist.version not in req.specifier:
            raise ValueError(f"Expected runtime dependency {req}, found {dist.version}")
        packages.add(name)
        for enabled in {"", *req.extras}:
            if (name, enabled) not in seen:
                seen.add((name, enabled))
                pending.extend((r, enabled) for r in _requirements(dist))
    return packages


def environment_lock(wheel: ConsumerWheel | None = None, *, extras: tuple[str, ...] = ()) -> bytes:
    """Pin the active library, dependency closure and any consumer requirements."""
    packages = {}
    for name in _dependency_names(wheel, extras):
        payload = installed_payload(name)
        packages[name] = {"version": payload.version, "sha256": payload.digest()}
    # Extras are dependency groups. Their distribution names can differ (aws selects boto3).
    if extras:
        dist = _distribution(_LIBRARY)
        if _editable(dist):
            project = tomllib.loads((_SOURCE.parents[1] / "pyproject.toml").read_text())
            groups = project["project"].get("optional-dependencies", {})
        else:
            groups = dist.metadata.get_all("Provides-Extra", [])
        if missing := set(extras).difference(groups):
            raise ValueError(f"Unknown model dependencies: {sorted(missing)}")
    lock = _json(
        {**_host(), "packages": packages, **({"extras": sorted(extras)} if extras else {})}
    )
    _check_lock(lock, wheel)
    return lock


def runtime_pins(lock: bytes, wheel: ConsumerWheel | None) -> dict:
    """Reject invalid or incompatible locks before reading the cache."""
    if wheel is not None:
        validate_wheel(wheel)
    _check_lock(lock, wheel)
    recorded = json.loads(lock)
    for key, active in _host().items():
        if recorded.get(key) != active:
            raise ValueError(f"Runtime requires {key} {recorded.get(key)}, found {active}")
    return recorded["packages"]


def matching_payload(name: str, pin: dict, *, retained: Path | None = None) -> Payload:
    expected = f"{name}=={pin['version']} sha256={pin['sha256']}"
    try:
        payload = installed_payload(name, retained=retained)
        if payload.version != pin["version"] or payload.digest() != pin["sha256"]:
            raise ValueError(f"Found a different installation of {name}")
    except (ValueError, OSError) as exc:
        raise ValueError(f"Runtime requires {expected}. {exc}") from exc
    return payload


def assert_wheel(wheel: ConsumerWheel, *, site: Path | None = None) -> None:
    """Check original wheel provenance, installed payload and import resolution."""
    if site is None:
        dist = _distribution(wheel.distribution)
    else:
        info = "-".join(wheel.filename.split("-")[:2]) + ".dist-info"
        dist = metadata.Distribution.at(site / info)
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    digest = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
    if dist.version != wheel.version or digest != wheel.sha256:
        raise ValueError(f"Expected {wheel.filename} sha256={wheel.sha256}")
    with ZipFile(BytesIO(wheel.data)) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or entry.filename.endswith(".dist-info/RECORD"):
                continue
            relative = entry.filename
            parts = relative.split("/", 2)
            if parts[0].endswith(".data"):
                if parts[1] not in {"purelib", "platlib"}:
                    continue  # Installer-generated scripts and non-importable data files.
                relative = parts[2]
            installed = Path(dist.locate_file(relative))
            if (
                not installed.is_file()
                or _digest(installed) != sha256(archive.read(entry)).hexdigest()
            ):
                raise ValueError(f"Installed wheel file differs: {relative}")
    if site is not None:
        return  # The prepared interpreter checks its own import resolution at startup.
    root = wheel.package.split(".")[0]
    installed_root = Path(dist.locate_file(root)).resolve()
    spec = find_spec(root)
    paths = [] if spec is None else list(spec.submodule_search_locations or ())
    if not paths or any(Path(path).resolve() != installed_root for path in paths):
        raise ValueError(f"{wheel.package} does not resolve to the installed wheel")
    for name, module in list(sys.modules.items()):
        if name == root or name.startswith(root + "."):
            path = getattr(module, "__file__", None)
            if path and not Path(path).resolve().is_relative_to(installed_root):
                raise ValueError(f"{name} was imported outside the installed wheel")


def assert_runtime(lock: bytes, wheel: ConsumerWheel | None = None) -> None:
    """Read-only verification of a prepared service or the caller's current interpreter."""
    try:
        pins = runtime_pins(lock, wheel)
        if (
            missing := _dependency_names(wheel, tuple(json.loads(lock).get("extras", ())))
            - pins.keys()
        ):
            raise ValueError(f"Unpinned runtime dependencies: {sorted(missing)}")
        for name, pin in pins.items():
            matching_payload(name, pin)
        if wheel is not None:
            assert_wheel(wheel)
    except (OSError, ValueError) as exc:
        detail = f" Required wheel {wheel.filename} sha256={wheel.sha256}." if wheel else ""
        raise ValueError(f"{exc}.{detail} Use isolated=True with a prepared cache.") from exc

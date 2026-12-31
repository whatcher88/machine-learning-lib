"""Offline builds of consumer distributions from immutable input snapshots."""

import json
import os
import subprocess
import sys
import sysconfig
import tomllib
from collections.abc import Mapping
from hashlib import file_digest, sha256
from importlib import metadata
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from .wheel import ConsumerWheel, check_package, read_wheel


def _owner(project: Path, package: str) -> Path | ConsumerWheel:
    """Find a source distribution (including a parent repo) or a retained wheel."""
    path = Path(*package.split("."))
    sources = [
        root for root in (project, *project.parents)
        if (root / "pyproject.toml").is_file()
        and ((root / "src" / path).is_dir() or (root / path).is_dir())
    ]
    owners = {
        canonicalize_name(name)
        for name in metadata.packages_distributions().get(path.parts[0], ())
    }
    if len(sources) > 1 or len(owners) > 1:
        raise ValueError(f"Ambiguous distribution for {package}: {sources}, {owners}")
    if sources:
        if owners:
            config = tomllib.loads((sources[0] / "pyproject.toml").read_text("utf-8"))
            if canonicalize_name(config["project"]["name"]) not in owners:
                raise ValueError(f"Ambiguous distribution for {package}: {sources}, {owners}")
        return sources[0]
    if not owners:
        raise ValueError(f"No distribution owns {package}")

    dist = metadata.distribution(owners.pop())
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    url = urlsplit(origin.get("url", ""))
    if url.scheme == "file" and url.netloc in ("", "localhost"):
        local = Path(unquote(url.path))
        if origin.get("dir_info", {}).get("editable"):
            return local
        if local.suffix == ".whl" and local.is_file():
            wheel = read_wheel(local.name, local.read_bytes(), package)
            expected = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
            if (
                wheel.sha256 != expected or wheel.version != dist.version
                or canonicalize_name(wheel.distribution) != canonicalize_name(dist.name)
            ):
                raise ValueError(f"Installed distribution differs from {local.name}")
            return wheel
    raise ValueError(f"Missing original wheel or source for {package}")


def _build_tools(requirements: list[str]) -> dict[str, str]:
    """Pin the active backend and its dependencies in the build key."""
    versions = {}
    pending = list(requirements)
    while pending:
        req = Requirement(pending.pop())
        if req.marker and not req.marker.evaluate():
            continue
        name = canonicalize_name(req.name)
        dist = metadata.distribution(name)
        if dist.version not in req.specifier:
            raise ValueError(f"Build requires {req}, found {dist.version}")
        if name not in versions:
            versions[name] = dist.version
            pending.extend(dist.requires or ())
    return versions


def _snapshot(root: Path, target: Path, excluded: set[Path]) -> dict[str, tuple[int, str]]:
    # Build the copies we hashed, even if the checkout changes during a build.
    def fail(error: OSError) -> None:
        raise error

    inputs = {}
    for directory, dirs, files in os.walk(root, onerror=fail):
        base = Path(directory)
        dirs[:] = [
            name for name in dirs
            if name not in {".git", ".venv", ".ml", ".pytest_cache", "__pycache__"}
            and base / name not in excluded
        ]
        for name in dirs + files:
            if (base / name).is_symlink():
                raise ValueError(f"Symlink in build inputs: {base / name}")
        for name in files:
            source = base / name
            if source in excluded or source.suffix in (".pyc", ".pyo"):
                continue
            relative = source.relative_to(root)
            dest = target / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, dest)
            with dest.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            inputs[relative.as_posix()] = (dest.stat().st_mode, digest)
    return inputs


# Use the declared PEP 517 hook in a separate interpreter with preinstalled
# build requirements. Never import the checkout into the training process.
_BUILD = """
import importlib, json, sys
backend, output, settings = sys.argv[1:]
module, _, attr = backend.partition(":")
hook = importlib.import_module(module)
if attr:
    for part in attr.split("."):
        hook = getattr(hook, part)
hook.build_wheel(output, config_settings=json.loads(settings))
"""


def _build(source: Path, output: Path, backend: str, settings: dict[str, str]) -> None:
    subprocess.run(
        [sys.executable, "-I", "-c", _BUILD, backend, str(output), json.dumps(settings)],
        cwd=source, check=True,
    )


def _read_output(directory: Path, package: str, distribution: str) -> ConsumerWheel:
    files = list(directory.glob("*.whl"))
    if len(files) != 1:
        raise ValueError(f"Expected one wheel in {directory}")
    wheel = read_wheel(files[0].name, files[0].read_bytes(), package)
    if canonicalize_name(wheel.distribution) != canonicalize_name(distribution):
        raise ValueError(f"Expected {distribution}, got {wheel.distribution}")
    return wheel


def build_wheel(
    project_root: Path, components_package: str | None, *, cache_dir: Path,
    settings: Mapping[str, str] | None = None, templates_dir: Path = Path("templates"),
) -> ConsumerWheel | None:
    """Return the training wheel, or skip discovery entirely for built-ins."""
    if components_package is None:
        return None
    check_package(components_package)
    project = project_root.resolve()
    root = _owner(project, components_package)
    if isinstance(root, ConsumerWheel):
        return root
    cache = cache_dir.resolve()
    if cache == root:
        raise ValueError("Wheel cache must be distinct from the source root")
    cache.mkdir(parents=True, exist_ok=True)
    excluded = {
        cache, root / ".git", root / "dist", root / "build", project / "mlproject.yaml",
        (project / templates_dir).resolve(), project / "leaderboards", project / "data",
        project / "dataset.duckdb", project / "leaderboard.yaml",
    }
    if project != root and project.is_relative_to(root):
        excluded.add(project.parent if project.parent.name == "projects" else project)

    with TemporaryDirectory(dir=cache) as work:
        source = Path(work) / "source"
        inputs = _snapshot(root, source, excluded)
        config = tomllib.loads((source / "pyproject.toml").read_text("utf-8"))
        system = config["build-system"]
        distribution = config["project"]["name"]
        options = dict(settings or {})
        key = {
            "inputs": inputs, "settings": options, "tools": _build_tools(system["requires"]),
            "python": sys.version, "platform": sysconfig.get_platform(),
            "abi": sysconfig.get_config_var("SOABI"),
        }
        entry = cache / sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        if not entry.exists():
            output = Path(work) / "output"
            output.mkdir()
            _build(source, output, system["build-backend"], options)
            wheel = _read_output(output, components_package, distribution)
            (output / "sha256").write_text(wheel.sha256, encoding="ascii")
            try:
                output.rename(entry)
                return wheel
            except OSError:
                if not entry.is_dir():  # A concurrent publisher may have won.
                    raise

        wheel = _read_output(entry, components_package, distribution)
        if wheel.sha256 != (entry / "sha256").read_text("ascii"):
            raise ValueError(f"Cached wheel digest mismatch: {entry}")
        return wheel

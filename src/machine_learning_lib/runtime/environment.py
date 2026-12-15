"""Content-addressed offline environments shared by training and isolated loading."""

import csv
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from ..artifacts import ConsumerWheel
from .lock import Payload, _json, assert_wheel, matching_payload, runtime_pins


def default_cache_dir() -> Path:
    return Path(
        os.environ.get("ML_CACHE_DIR", Path.home() / ".cache/machine-learning-lib")
    ).expanduser()


@contextmanager
def _exclusive(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _retained(cache: Path, name: str, pin: dict) -> Path:
    """Retain immutable, relocatable dependency files for later offline restores."""
    target = cache / "packages" / pin["sha256"]
    with _exclusive(target.with_suffix(".lock")):
        if target.is_dir():
            matching_payload(name, pin, retained=target)
        else:
            package = matching_payload(name, pin)
            with tempfile.TemporaryDirectory(dir=target.parent) as work:
                staging = Path(work)
                files = {}
                for relative, original in package.files.items():
                    copy = staging / relative
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original, copy)
                    files[relative] = copy
                if (
                    Payload(name, package.version, files, package.metadata_dir).digest()
                    != pin["sha256"]
                ):
                    raise ValueError(f"Runtime package changed during preparation: {name}")
                # Advertise a regular, non-editable installation in the prepared interpreter.
                record = staging / package.metadata_dir / "RECORD"
                with record.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerows((key, "", "") for key in files)
                    writer.writerow((f"{package.metadata_dir}/RECORD", "", ""))
                staging.rename(target)
    return target


def _run(python: Path, *args: str, data: bytes | None = None) -> None:
    result = subprocess.run(
        [str(python), "-I", "-B", *args],
        input=data,
        cwd=python.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode:
        raise ValueError(
            f"Offline runtime preparation failed: {result.stdout.decode(errors='replace')}"
        )


_CHECK = """
import sys
from pathlib import Path
from machine_learning_lib.artifacts import read_wheel
from machine_learning_lib.runtime import assert_runtime

wheel = None
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
    wheel = read_wheel(path.name, path.read_bytes(), sys.argv[2])
assert_runtime(sys.stdin.buffer.read(), wheel)
"""


def _site(root: Path) -> Path:
    return root / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"


def _pointers(root: Path, packages: list[Path]) -> str:
    return "".join(os.path.relpath(path, _site(root)) + "\n" for path in packages)


def _prepare(staging: Path, roots: list[Path], lock: bytes, wheel: ConsumerWheel | None) -> None:
    venv.EnvBuilder(with_pip=True, symlinks=True).create(staging)
    python = staging / "bin/python"
    pip = ["-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input"]
    # Python 3.11 seeds its own setuptools before the retained paths. Remove
    # only that bootstrap copy, before attaching any locked packages.
    if "setuptools" in json.loads(lock)["packages"] and any(
        _site(staging).glob("setuptools-*.dist-info")
    ):
        _run(python, *pip, "uninstall", "-y", "setuptools")
    # Each root is a retained, locked payload. Never point at the caller's site or source.
    (_site(staging) / "_ml_runtime.pth").write_text(_pointers(staging, roots), encoding="utf-8")
    verify = []
    if wheel:
        # A stable path keeps the origin URL valid after the private environment is published.
        source = staging.parent.parent / "consumer-wheels" / wheel.sha256 / wheel.filename
        with _exclusive(source.with_suffix(".lock")):
            if not source.exists():
                with tempfile.TemporaryDirectory(dir=source.parent) as temp:
                    incoming = Path(temp) / source.name
                    incoming.write_bytes(wheel.data)
                    incoming.rename(source)
            if source.read_bytes() != wheel.data:
                raise ValueError(f"Retained wheel differs from {wheel.filename}")
        _run(python, *pip, "install", "--no-index", "--no-deps", "--no-compile", str(source))
        verify = [str(source), wheel.package]
    _run(python, *pip, "check")
    _run(python, "-c", _CHECK, *verify, data=lock)


def prepare_environment(
    lock: bytes,
    wheel: ConsumerWheel | None,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Return the interpreter of a verified, atomically published private environment."""
    pins = runtime_pins(lock, wheel)
    cache = (cache_dir or default_cache_dir()).resolve()
    receipt = {
        "format": 1,
        "lock_sha256": sha256(lock).hexdigest(),
        "wheel_sha256": wheel.sha256 if wheel else None,
    }
    target = cache / "environments" / sha256(_json(receipt)).hexdigest()
    python = target / "bin/python"
    with _exclusive(target.with_suffix(".lock")):
        roots = [_retained(cache, name, pin) for name, pin in pins.items()]
        if target.exists():
            pointers = _site(target) / "_ml_runtime.pth"
            if (
                (target / "provisioned.json").is_file()
                and python.is_file()
                and python.samefile(sys.executable)
                and pointers.is_file()
                and pointers.read_text(encoding="utf-8") == _pointers(target, roots)
            ):
                previous = json.loads((target / "provisioned.json").read_bytes())
                if previous == receipt:
                    if wheel:
                        assert_wheel(wheel, site=_site(target))
                    return python
            raise ValueError(f"Incomplete runtime environment at {target}")
        with tempfile.TemporaryDirectory(dir=target.parent) as work:
            staging = Path(work)
            _prepare(staging, roots, lock, wheel)
            (staging / "provisioned.json").write_bytes(_json(receipt))
            staging.rename(target)
    return python

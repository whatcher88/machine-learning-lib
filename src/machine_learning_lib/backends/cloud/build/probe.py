"""Run with python -I inside the image. No checkout, daemon or provider SDK."""

import argparse
import json
import sys
import sysconfig
from contextlib import redirect_stdout
from hashlib import sha256
from importlib import metadata
from pathlib import Path

from packaging.utils import parse_wheel_filename
from packaging.version import Version

from ....registry import Registry
from ....runtime import assert_runtime, environment_lock
from ....runtime.lock import installed_payload
from ..images import Export, catalog
from .evidence import Evidence
from .installed import ROOT, retained_wheel, training_inputs
from .target import Device, TargetLock


def installed_device(versions: dict[str, str]) -> Device:
    """Check build capability. A Docker builder need not have an attached accelerator."""
    if "torch" in versions:
        import torch

        if torch.version.cuda:
            return "cuda"
    return "cpu"


def seal(root: Path, target: TargetLock, *, base: bool) -> bytes:
    """Bind the actual installed payload to the approved wheels, including inherited pins."""
    wheel = retained_wheel(root, target)
    pins = {}
    if not base:
        inherited = (root / "base.lock").read_bytes()
        assert_runtime(inherited)
        pins = json.loads(inherited)["packages"]
    for filename, digest in target.wheels.items():
        if wheel and filename == wheel.filename:
            continue
        name, version, _, _ = parse_wheel_filename(filename)
        if name in pins:
            raise ValueError(f"Project layer replaces base package {name}")
        dist = metadata.distribution(name)
        origin = json.loads(dist.read_text("direct_url.json") or "{}")
        actual = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
        if digest != actual or version != Version(dist.version):
            raise ValueError(f"Installed distribution differs from locked wheel {filename}")
        pins[name] = {"version": dist.version, "sha256": installed_payload(name).digest()}

    runtime = json.loads(environment_lock(wheel, extras=target.extras))
    missing = runtime["packages"].keys() - pins.keys()
    if missing:
        raise ValueError(f"Missing required wheels from target lock: {sorted(missing)}")
    # Include provider and optional packages outside the model dependency closure.
    runtime["packages"] = pins
    lock = json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()
    assert_runtime(lock, wheel)
    return lock


def inspect_image(root: Path = ROOT) -> Evidence:
    target = TargetLock.model_validate_json((root / "target.json").read_bytes())
    lock, wheel = training_inputs(root)
    assert_runtime(lock, wheel)
    versions = {k: v["version"] for k, v in json.loads(lock)["packages"].items()}
    registry = Registry(wheel.package if wheel else None)
    entries = tuple(Export(kind=k, name=n, path=p) for k, n, p in catalog(registry))
    platform = sysconfig.get_platform()
    return Evidence(
        schema_version=1,
        target_digest=target.digest,
        base_digest=target.base_digest,
        platform="linux/amd64" if platform == "linux-x86_64" else platform,
        python=f"{sys.version_info.major}.{sys.version_info.minor}",
        runtime_digest=sha256(lock).hexdigest(),
        package_digest=wheel.sha256 if wheel else None,
        package_versions=versions,
        catalog=entries,
        device=installed_device(versions),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base", choices=("cpu", "cuda"))
    mode.add_argument("--seal", action="store_true")
    options = parser.parse_args()
    target = TargetLock.model_validate_json((ROOT / "target.json").read_bytes())
    with redirect_stdout(sys.stderr):
        if options.base or options.seal:
            if options.base and (target.consumer or target.device != options.base):
                raise ValueError("Wrong base recipe")
            lock = seal(ROOT, target, base=bool(options.base))
            if options.base:
                if "boto3" not in json.loads(lock)["packages"]:
                    raise ValueError("The training base requires the aws extra and its locked wheels")
                (ROOT / "base.lock").write_bytes(lock)
            (ROOT / "environment.lock").write_bytes(lock)
        evidence = inspect_image()
        evidence.verify(target)
    print(evidence.model_dump_json())


if __name__ == "__main__":
    main()

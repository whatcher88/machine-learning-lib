"""Validate observations independently of the registry's image manifest digest."""

from packaging.utils import parse_wheel_filename
from packaging.version import Version

from ..images import Export
from ..request import Record, Sha256
from .target import Device, Digest, TargetLock


class Evidence(Record):
    target_digest: Sha256
    platform: str
    python: str
    base_digest: Digest
    runtime_digest: Sha256
    package_digest: Sha256 | None
    package_versions: dict[str, str]
    catalog: tuple[Export, ...]
    device: Device

    def verify(self, target: TargetLock) -> None:
        if self.target_digest != target.digest or self.base_digest != target.base_digest:
            raise ValueError("Wrong target lock or base digest")
        if (self.platform, self.python) != (target.platform, target.python):
            raise ValueError("Wrong platform or Python version")
        if self.device != target.device:
            raise ValueError("Wrong image device")
        consumer = target.consumer
        if self.package_digest != (target.wheels[consumer.filename] if consumer else None):
            raise ValueError("Wrong consumer wheel hash")
        expected = consumer.catalog if consumer else ()
        if sorted((e.kind, e.name, e.path) for e in expected) != sorted(
            (e.kind, e.name, e.path) for e in self.catalog
        ):
            raise ValueError("Installed catalog differs from expected consumer exports")
        if "machine-learning-lib" not in self.package_versions:
            raise ValueError("Missing library runtime")
        for filename in target.wheels:
            if consumer and filename == consumer.filename:
                continue
            name, version, _, _ = parse_wheel_filename(filename)
            if (
                name not in self.package_versions
                or Version(self.package_versions[name]) != version
            ):
                raise ValueError(f"Wrong installed version for {name}")

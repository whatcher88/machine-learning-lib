"""Read a regular consumer wheel without importing any of its modules."""

import stat
from dataclasses import dataclass, field
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
from platform import python_version
from zipfile import BadZipFile, ZipFile

from packaging.specifiers import SpecifierSet
from packaging.tags import parse_tag, sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


def check_path(path: str) -> None:
    if (
        not isinstance(path, str)
        or any(part in {"", ".", ".."} for part in path.split("/"))
        or any(char in path for char in ("\\", ":", "\0"))
    ):
        raise ValueError(f"Unsafe member path: {path!r}")


def check_package(package: str) -> None:
    if not isinstance(package, str) or not all(p.isidentifier() for p in package.split(".")):
        raise ValueError(f"Invalid import package: {package!r}")


@dataclass(frozen=True)
class ConsumerWheel:
    """Keep these exact bytes from preparation through publication."""

    filename: str
    data: bytes = field(repr=False)
    distribution: str
    version: str
    package: str
    tags: tuple[str, ...]
    sha256: str

    @property
    def path(self) -> str:
        return f"packages/{self.filename}"

    def descriptor(self) -> dict[str, object]:
        return {
            "path": self.path, "distribution": self.distribution, "version": self.version,
            "package": self.package, "tags": list(self.tags), "sha256": self.sha256,
        }


def read_wheel(filename: str, data: bytes, package: str) -> ConsumerWheel:
    """Check ownership, embedded metadata and compatibility with this interpreter."""
    check_package(package)
    check_path(filename)
    if "/" in filename or not isinstance(data, bytes):
        raise ValueError("Expected a wheel filename and immutable wheel bytes")
    name, version, _, tags = parse_wheel_filename(filename)
    if tags.isdisjoint(sys_tags()):
        raise ValueError(f"Incompatible wheel tags: {filename}")

    prefix = package.replace(".", "/") + "/"
    dist_info = "-".join(filename.split("-")[:2]) + ".dist-info/"
    try:
        with ZipFile(BytesIO(data)) as wheel:
            names = set()
            for entry in wheel.infolist():
                path = entry.orig_filename.removesuffix("/")
                check_path(path)
                if path in names or stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError(f"Duplicate or linked wheel member: {path}")
                names.add(path)
            if not any(path.startswith(prefix) for path in names):
                raise ValueError(f"{filename} does not contain {package}")
            if dist_info + "RECORD" not in names or wheel.testzip() is not None:
                raise ValueError(f"Incomplete or corrupt wheel: {filename}")
            metadata = BytesParser().parsebytes(wheel.read(dist_info + "METADATA"))
            info = BytesParser().parsebytes(wheel.read(dist_info + "WHEEL"))
    except (BadZipFile, KeyError) as exc:
        raise ValueError(f"Invalid wheel: {filename}") from exc

    distribution = metadata.get("Name", "")
    release = metadata.get("Version", "")
    if canonicalize_name(distribution) != name or Version(release) != version:
        raise ValueError(f"Wheel metadata does not match {filename}")
    if python_version() not in SpecifierSet(metadata.get("Requires-Python", "")):
        raise ValueError(f"Incompatible Requires-Python in {filename}")
    if {tag for value in info.get_all("Tag", []) for tag in parse_tag(value)} != tags:
        raise ValueError(f"Wheel tags do not match {filename}")
    return ConsumerWheel(
        filename, data, distribution, release, package,
        tuple(sorted(map(str, tags))), sha256(data).hexdigest(),
    )

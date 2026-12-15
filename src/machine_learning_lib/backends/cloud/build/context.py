"""Generate a disposable Docker context. Never pass a project directory to Docker."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from packaging.utils import parse_wheel_filename

from ....artifacts import ConsumerWheel
from ....runtime.lock import validate_wheel
from .target import TargetLock


def check_consumer(target: TargetLock, wheel: ConsumerWheel | None) -> None:
    expected = target.consumer
    if wheel is None:
        if expected:
            raise ValueError("Missing project wheel")
        return
    validate_wheel(wheel)
    if not expected or (wheel.package, wheel.filename) != (expected.package, expected.filename):
        raise ValueError("Wrong consumer wheel or package")
    if wheel.sha256 != target.wheels[wheel.filename]:
        raise ValueError("Consumer wheel hash differs from target")


def _check_members(wheel: Path) -> None:
    # Catch common accidental inclusions even inside a project wheel.
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            path = Path(name.lower())
            if (
                set(path.parts) & {".git", ".aws", ".ssh", ".venv", ".ml"}
                or path.name in {".netrc", "credentials", "id_rsa", "id_ed25519"}
                or path.name.startswith(".env")
                or path.suffix in {".pem", ".key", ".duckdb", ".parquet", ".csv"}
            ):
                raise ValueError(
                    f"Unexpected data or credential file in consumer wheel: {name}"
                )


@contextmanager
def prepare_context(
    target: TargetLock,
    wheelhouse: Path,
    *,
    wheel: ConsumerWheel | None = None,
    base: bool = False,
) -> Iterator[Path]:
    # Revalidate mappings even when a caller has edited a nested dict after parsing.
    target = TargetLock.model_validate(target.model_dump())
    check_consumer(target, wheel)
    names = {parse_wheel_filename(f)[0] for f in target.wheels}
    if ("machine-learning-lib" in names) != base or (base and wheel):
        raise ValueError("Only the base must install the library wheel")
    recipe = target.device if base else "consumer"
    with TemporaryDirectory(prefix="ml-image-") as directory:
        root = Path(directory)
        copyfile(Path(__file__).with_name(f"Dockerfile.{recipe}"), root / "Dockerfile")
        (root / "target.json").write_text(target.model_dump_json(), encoding="utf-8")
        (root / "wheelhouse").mkdir()
        lines = []
        for name, digest in sorted(target.wheels.items()):
            retained = wheel and name == wheel.filename
            folder = "wheelhouse" if base or retained else "dependencies"
            dest = root / folder / name
            dest.parent.mkdir(exist_ok=True)
            if retained:
                dest.write_bytes(wheel.data)
                _check_members(dest)
            else:
                source = wheelhouse / name
                if source.is_symlink() or not source.is_file():
                    raise ValueError(f"Expected a regular wheel file: {name}")
                copyfile(source, dest)
            with dest.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Wheel hash mismatch: {name}")
            info = "-".join(name.split("-")[:2]) + ".dist-info/"
            try:
                with ZipFile(dest) as archive:
                    for member in ("WHEEL", "METADATA", "RECORD"):
                        archive.getinfo(info + member)
            except (BadZipFile, KeyError) as exc:
                raise ValueError(f"Invalid or misnamed wheel: {name}") from exc
            prefix = "/opt" if folder == "wheelhouse" else "/mnt/context"
            lines.append(f"{prefix}/{folder}/{name} --hash=sha256:{digest}\n")
        (root / "requirements.lock").write_text("".join(lines), encoding="ascii")
        yield root

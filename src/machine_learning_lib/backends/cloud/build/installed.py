"""Read the payload used by both image inspection and the training launcher."""

from pathlib import Path

from ....artifacts import ConsumerWheel, read_wheel
from .context import check_consumer
from .target import TargetLock

ROOT = Path("/opt/ml-image")


def retained_wheel(root: Path, target: TargetLock) -> ConsumerWheel | None:
    spec = target.consumer
    if not spec:
        return None
    path = root.parent / "wheelhouse" / spec.filename
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing retained consumer wheel")
    wheel = read_wheel(path.name, path.read_bytes(), spec.package)
    check_consumer(target, wheel)
    return wheel


def training_inputs(root: Path = ROOT) -> tuple[bytes, ConsumerWheel | None]:
    """Hand these exact bytes to cloud.worker.execute, which verifies them before fit."""
    target = TargetLock.model_validate_json((root / "target.json").read_bytes())
    return (root / "environment.lock").read_bytes(), retained_wheel(root, target)

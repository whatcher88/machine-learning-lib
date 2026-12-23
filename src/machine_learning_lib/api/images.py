"""Build and publish a project image in separate, restartable steps."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from ..backends.cloud import aws, build
from ..results._tables import digest
from .projects import _project


def _paths(project, profile, target):
    config = aws.profile_for(project, profile)
    image = project.marker.images.get(config.image)
    if not image or not image.receipt:
        raise ValueError("Configure an image with a project-relative receipt path")
    root = project.settings_root
    receipt = (root / image.receipt).resolve()
    if not receipt.is_relative_to(root) or receipt.suffix != ".json":
        raise ValueError("Expected a JSON receipt inside the project")
    lock_path = (root / (target or Path(image.receipt).with_suffix(".lock.json"))).resolve()
    built = root / ".ml" / "images" / (digest(profile) + ".json")
    if len({receipt, lock_path, built.resolve()}) != 3 or not built.resolve().is_relative_to(root):
        raise ValueError("Use separate image receipt, build and target files")
    lock = build.TargetLock.model_validate_json(lock_path.read_bytes())
    return config, lock, built, receipt


def _save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as staging:
        staging.write(record.model_dump_json(indent=2).encode())
    Path(staging.name).replace(path)


def build_image(*, profile, project=None, target=None, wheelhouse=None) -> build.BuiltImage:
    """Check inputs, build locally and retain the inspected ID for an explicit push."""
    handle = _project(project)
    _, lock, path, _ = _paths(handle, profile, target)
    result = build.build_image(
        handle,
        profile,
        target=lock,
        wheelhouse=handle.settings_root / (wheelhouse or ".ml/wheelhouse"),
    )
    _save(path, result)
    return result


def push_image(*, profile, project=None, target=None):
    """Publish only the previously inspected image and atomically save the verified receipt."""
    handle = _project(project)
    config, lock, path, receipt = _paths(handle, profile, target)
    built = build.BuiltImage.model_validate_json(path.read_bytes())
    clients = aws.session(config.region)
    registry = aws.account_id(clients, config)
    result = build.publish_image(
        handle, profile, built, target=lock, registry_id=registry, ecr=clients.client("ecr")
    )
    _save(receipt, result)
    return result

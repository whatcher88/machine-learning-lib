"""Join YAML profiles to an approved target lock, local build and explicit publish."""

import re
from pathlib import Path

from ....artifacts import build_wheel
from ....config import Project
from ....runtime import default_cache_dir
from ..images import ImageReceipt
from ..request import Record
from .context import check_consumer, prepare_context
from .docker import Docker
from .ecr import push_manifest
from .evidence import Evidence
from .target import Digest, TargetLock


class BuiltImage(Record):
    """Serializable handoff between separate build and push commands."""

    image_id: Digest
    region: str
    repository: str
    evidence: Evidence


def _inputs(project: Project, profile: str, target: TargetLock):
    config = project.marker.profiles.get(profile)
    if not config or config.backend != "sagemaker":
        raise ValueError("Expected a SageMaker profile")
    image = project.marker.images.get(config.image)
    if not image:
        raise ValueError("Missing project image configuration")
    if not re.fullmatch(r"[a-z][a-z0-9-]*-[0-9]+", config.region):
        raise ValueError("Invalid ECR region")
    if not re.fullmatch(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", image.repository):
        raise ValueError("Invalid ECR repository")
    if image.base not in (target.base_image, target.base_image.split("@")[0]):
        raise ValueError("Trusted base differs from selected image")
    if config.device != target.device:
        raise ValueError("Wrong target device for profile")
    wheel = build_wheel(
        project.root,
        project.registry.package,
        cache_dir=default_cache_dir() / "wheels",
        templates_dir=project.templates,
    )
    check_consumer(target, wheel)
    return config.region, image.repository, wheel


def build_base(*, target: TargetLock, wheelhouse: Path, docker: Docker | None = None) -> str:
    """Build and verify one shared base locally. Base release is a separate trust step."""
    engine = docker or Docker()
    with prepare_context(target, wheelhouse, base=True) as context:
        image_id = engine.build(context, target)
    engine.inspect(image_id).verify(target)
    return image_id


def build_image(
    project: Project,
    profile: str,
    *,
    target: TargetLock,
    wheelhouse: Path,
    docker: Docker | None = None,
) -> BuiltImage:
    """Build only. The expected catalog and hashes must come from a trusted lock."""
    region, repository, wheel = _inputs(project, profile, target)
    engine = docker or Docker()
    with prepare_context(target, wheelhouse, wheel=wheel) as context:
        image_id = engine.build(context, target)
    evidence = engine.inspect(image_id)
    evidence.verify(target)
    return BuiltImage(
        schema_version=1,
        image_id=image_id,
        region=region,
        repository=repository,
        evidence=evidence,
    )


def publish_image(
    project: Project,
    profile: str,
    built: BuiltImage,
    *,
    target: TargetLock,
    registry_id: str,
    docker: Docker | None = None,
    ecr=None,
) -> ImageReceipt:
    """Recheck local inputs and installed evidence before pushing. Return a verified receipt."""
    region, repository, _ = _inputs(project, profile, target)
    if (region, repository) != (built.region, built.repository):
        raise ValueError("Region or repository differs from build")
    engine = docker or Docker()
    evidence = engine.inspect(built.image_id)
    evidence.verify(target)
    if evidence != built.evidence:
        raise ValueError("Image evidence changed since build")
    uri = push_manifest(
        engine,
        built.image_id,
        registry_id=registry_id,
        repository=repository,
        region=region,
        ecr=ecr,
    )
    return ImageReceipt(
        schema_version=1,
        image_uri=uri,
        base_digest=evidence.base_digest,
        runtime_digest=evidence.runtime_digest,
        package_digest=evidence.package_digest,
        package_versions=evidence.package_versions,
        catalog=evidence.catalog,
        device=evidence.device,
    )

"""Compare the target image receipt to the installed consumer before dispatch."""

from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from .request import ImageURI, Record, Sha256


class Export(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    kind: str
    name: str
    path: str


class ImageReceipt(Record):
    image_uri: ImageURI
    base_digest: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
    runtime_digest: Sha256
    package_digest: Sha256 | None
    package_versions: dict[str, str]
    catalog: tuple[Export, ...]
    device: Literal["cpu", "cuda"]


def catalog(registry):
    return sorted(
        (entry.kind, entry.name, entry.path) for entry in registry.components() if not entry.builtin
    )


def image_receipt(project, profile) -> ImageReceipt:
    """Read the receipt of the profile's image and compare it with the project settings."""
    image = project.marker.images.get(profile.image)
    if image is None or not image.receipt:
        raise ValueError(f"Expected an image receipt for {profile.image!r}")
    root = project.settings_root
    path = (root / image.receipt).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Expected an image receipt inside the project")
    receipt = ImageReceipt.model_validate_json(path.read_bytes())
    registry, target = receipt.image_uri.split("/", 1)
    if registry.split(".")[3] != profile.region or target.split("@")[0] != image.repository:
        raise ValueError("image_uri differs from the selected region or repository")
    if "@" in image.base and image.base.split("@")[-1] != receipt.base_digest:
        raise ValueError("base_digest differs from the pinned base image")
    if receipt.device != profile.device:
        raise ValueError("Image device differs from the selected profile")
    return receipt


def bind_image(project, plan: dict) -> None:
    """Validate locally. ECR and S3 access checks belong to the submitting backend."""
    from .worker import board_file  # The worker reads receipts with this module.

    if plan["task"] == "evaluate":
        raise ValueError("SageMaker evaluation requires staging a frozen model")
    profile = project.marker.profiles[plan["profile"]]
    receipt = image_receipt(project, profile)
    if receipt.package_digest != plan["package_digest"]:
        raise ValueError("Image package_digest differs from the consumer wheel")
    if sorted((e.kind, e.name, e.path) for e in receipt.catalog) != catalog(project.registry):
        raise ValueError("Image catalog differs from installed consumer exports")
    for name, version in plan["package_versions"].items():
        if receipt.package_versions.get(name) != version:
            raise ValueError(f"Incompatible image package_versions for {name}")
    prefix = urlsplit(profile.s3_prefix)
    if (
        prefix.scheme != "s3"
        or not prefix.netloc
        or prefix.netloc != prefix.hostname
        or prefix.query
        or prefix.fragment
        or ".." in prefix.path.split("/")
    ):
        raise ValueError("Expected an S3 bucket and optional prefix without credentials")
    if plan["dataset"]["source"] != "parquet" or not Path(plan["dataset"]["uri"]).is_file():
        raise ValueError("SageMaker staging requires one Parquet snapshot")
    # Refuse here, before anything is staged, rows of a leaderboard that no job could read.
    board_file(plan, Path(plan["dataset"]["uri"]), fetch=Path)
    # Target and planning host can have different platform-specific wheel hashes.
    if tracking := project.marker.tracking:
        if tracking.secret_arn:
            role = profile.role_arn.split(":")
            secret = tracking.secret_arn.split(":")
            if (secret[1], secret[3], secret[4]) != (role[1], profile.region, role[4]):
                raise ValueError("W&B secret belongs to another region or account")
        plan["tracking"] = tracking.model_dump(exclude_none=True)
    plan["cloud"] = receipt.model_dump(mode="json")
    plan["runtime_digest"] = receipt.runtime_digest
    plan["package_versions"] = receipt.package_versions

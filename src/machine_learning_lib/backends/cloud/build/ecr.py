"""Check the pushed manifest by digest, including its link to the inspected config."""

import json
import re
from hashlib import sha256

from pydantic import TypeAdapter

from .docker import Docker
from .target import Digest


def push_manifest(
    docker: Docker, image_id: str, *, registry_id: str, repository: str, region: str, ecr=None
) -> str:
    if not re.fullmatch("[0-9]{12}", registry_id):
        raise ValueError("Expected a 12-digit ECR registry ID")
    if ecr is None:
        import boto3

        ecr = boto3.client("ecr", region_name=region)
    if ecr.meta.region_name != region:
        raise ValueError("ECR region differs from selected profile")
    suffix = "amazonaws.com.cn" if region.startswith("cn-") else "amazonaws.com"
    destination = f"{registry_id}.dkr.ecr.{region}.{suffix}/{repository}"
    digest = TypeAdapter(Digest).validate_python(docker.push(image_id, destination))
    response = ecr.batch_get_image(
        registryId=registry_id, repositoryName=repository, imageIds=[{"imageDigest": digest}]
    )
    if response.get("failures") or len(response.get("images", [])) != 1:
        raise ValueError("Missing or ambiguous ECR image after push")
    image = response["images"][0]
    manifest = image.get("imageManifest", "")
    if (
        image.get("registryId") != registry_id
        or image.get("repositoryName") != repository
        or image.get("imageId", {}).get("imageDigest") != digest
        or "sha256:" + sha256(manifest.encode()).hexdigest() != digest
    ):
        raise ValueError("ECR registry, repository or manifest digest differs from push")
    if json.loads(manifest).get("config", {}).get("digest") != image_id:
        raise ValueError("Published config differs from inspected local image")
    return f"{destination}@{digest}"

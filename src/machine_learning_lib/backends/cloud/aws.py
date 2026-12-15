"""Regional SDK clients and read-only checks for an explicit cloud operation."""

from ...config._schema import SageMaker
from .s3 import S3ArtifactStore
from .s3._keys import location
from .sagemaker import SageMakerBackend


def session(region: str):
    try:
        import boto3
    except ImportError as exc:
        raise ImportError("Install machine-learning-lib[aws] for AWS operations") from exc
    return boto3.Session(region_name=region)


def profile_for(project, name: str | None) -> SageMaker:
    profiles = project.marker.profiles
    if name is None:
        choices = [k for k, v in profiles.items() if isinstance(v, SageMaker)]
        if len(choices) != 1:
            raise ValueError("Specify a SageMaker profile")
        name = choices[0]
    selected = profiles.get(name)
    if selected is None or selected.backend != "sagemaker":
        raise ValueError(f"Expected a SageMaker profile, got {name!r}")
    return selected


def account_id(clients, profile: SageMaker) -> str:
    account = clients.client("sts").get_caller_identity()["Account"]
    if account != profile.role_arn.split(":")[4]:
        raise ValueError("AWS account differs from the selected execution role")
    return account


def storage(clients, profile: SageMaker, account: str) -> S3ArtifactStore:
    bucket, _ = location(profile.s3_prefix)
    client = clients.client("s3")
    request = {"Bucket": bucket, "ExpectedBucketOwner": account}
    head = client.head_bucket(**request)
    region = head.get("BucketRegion") or head.get("ResponseMetadata", {}).get(
        "HTTPHeaders", {}
    ).get("x-amz-bucket-region")
    if region != profile.region:
        raise ValueError("S3 bucket region differs from the profile")
    if client.get_bucket_versioning(**request).get("Status") != "Enabled":
        raise ValueError("Enable S3 bucket versioning before using this profile")
    return S3ArtifactStore(client, s3_prefix=profile.s3_prefix)


def check_target(clients, profile: SageMaker, image_uri: str) -> None:
    role = clients.client("iam").get_role(RoleName=profile.role_arn.rsplit("/", 1)[1])
    if role["Role"]["Arn"] != profile.role_arn:
        raise ValueError("Unexpected SageMaker execution role")
    registry, target = image_uri.split("/", 1)
    repository, digest = target.split("@")
    response = clients.client("ecr").describe_images(
        registryId=registry.split(".")[0],
        repositoryName=repository,
        imageIds=[{"imageDigest": digest}],
    )
    if [item["imageDigest"] for item in response["imageDetails"]] != [digest]:
        raise ValueError("Missing pinned ECR image")


def backend(clients, store: S3ArtifactStore) -> SageMakerBackend:
    return SageMakerBackend(clients.client("sagemaker"), store, logs_client=clients.client("logs"))

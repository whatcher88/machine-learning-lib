"""Validate provider requests against the optional SDK, entirely offline."""

import json
from datetime import UTC, datetime

import pytest

from machine_learning_lib.backends.cloud import aws
from machine_learning_lib.backends.cloud.sagemaker.dispatch import Dispatch
from machine_learning_lib.runtime import environment_lock


def test_real_sdk_contract(monkeypatch, profile, objects, prepare):
    pytest.importorskip("boto3")
    from botocore.stub import Stubber
    from botocore.validate import validate_parameters

    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "offline")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "offline")
    session = aws.session(profile.region)
    clients = {name: session.client(name) for name in ("s3", "iam", "sts", "ecr", "sagemaker")}
    monkeypatch.setattr(session, "client", clients.__getitem__)
    account = "123456789012"
    bucket = {"Bucket": "example-ml", "ExpectedBucketOwner": account}
    image = prepare().request.image_uri
    digest = {"imageDigest": image.split("@")[1]}
    role = {
        "Path": "/",
        "RoleName": "ExampleTraining",
        "RoleId": "A" * 21,
        "Arn": profile.role_arn,
        "CreateDate": datetime(2026, 1, 1, tzinfo=UTC),
    }
    with (
        Stubber(clients["sts"]) as sts,
        Stubber(clients["s3"]) as s3,
        Stubber(clients["iam"]) as iam,
        Stubber(clients["ecr"]) as ecr,
    ):
        sts.add_response("get_caller_identity", {"Account": account}, {})
        s3.add_response("head_bucket", {"BucketRegion": profile.region}, bucket)
        s3.add_response("get_bucket_versioning", {"Status": "Enabled"}, bucket)
        iam.add_response("get_role", {"Role": role}, {"RoleName": "ExampleTraining"})
        ecr.add_response(
            "describe_images",
            {"imageDetails": [digest]},
            {"registryId": account, "repositoryName": "example-cpu", "imageIds": [digest]},
        )
        assert aws.account_id(session, profile) == account
        aws.storage(session, profile, account)
        aws.check_target(session, profile, image)
        for stub in (sts, s3, iam, ecr):
            stub.assert_no_pending_responses()

    service = clients["sagemaker"].meta.service_model
    request = Dispatch.load(objects, "example", "run-1").payload()
    validate_parameters(request, service.operation_model("CreateTrainingJob").input_shape)
    pins = json.loads(environment_lock(extras=("aws",)))["packages"]
    assert {"boto3", "botocore", "s3transfer"}.issubset(pins)

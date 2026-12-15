"""Run the shared staged fixture against the S3 adapter."""

import pytest
from fake_s3 import VersionedClient
from test_objects import staged  # noqa: F401 - shared fixture using the S3 store


@pytest.fixture
def client():
    service = VersionedClient()
    yield service
    assert all(stream.closed for stream in service.streams)


@pytest.fixture
def objects(client):
    from machine_learning_lib.backends.cloud.s3 import S3ArtifactStore

    return S3ArtifactStore(client, s3_prefix="s3://example-ml/tenant/runs/")

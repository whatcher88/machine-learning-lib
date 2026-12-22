"""ml.load() opens a SageMaker model from S3 only if the record of its run agrees."""

import json

import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.api import locations
from machine_learning_lib.backends.cloud.outputs import publish_outputs

BUCKET = "example-ml"
MODEL = "tenant/runs/projects/example/runs/train-1/model.tar.gz"
RECORD = MODEL.replace("model.tar.gz", "manifest.json")
URI = f"s3://{BUCKET}/{MODEL}"


@pytest.fixture
def reader(tmp_path):
    """Another project, which never trained or imported the model."""

    def reader(bucket=BUCKET):
        root = tmp_path / bucket
        root.mkdir()
        profile = {
            "backend": "sagemaker",
            "region": "us-east-1",
            "role_arn": "arn:aws:iam::123456789012:role/Training",
            "s3_prefix": f"s3://{bucket}/second",
            "image": "cpu",
            "instance_type": "ml.m5.large",
            "instance_count": 1,
            "timeout_seconds": 300,
            "max_concurrent_jobs": 1,
        }
        marker = {"project_name": "second", "profiles": {"remote": profile}}
        (root / "mlproject.yaml").write_text(yaml.safe_dump(marker))
        return ml.project(root)

    return reader


@pytest.fixture
def resolve(staged, objects, client, monkeypatch):
    # The staged model is a placeholder. Return what would be opened, with its trusted digest.
    monkeypatch.setattr(locations, "verify_archive", lambda data, trusted_sha256: data)
    publish_outputs(objects, *staged)

    def read(uri):
        bucket, key = uri.removeprefix("s3://").split("/", 1)
        return client._object(bucket, key, None)[1]

    return lambda project, uri=URI: locations.resolve_archive(uri, project, read_object=read)


def test_opens_a_model_that_the_record_of_its_run_pins(resolve, reader, sample_archive):
    project = reader()
    assert resolve(project) == sample_archive
    assert not project.results_path.exists()


def test_refuses_a_replaced_model(resolve, reader, client):
    client.seed(BUCKET, MODEL, b"replacement")
    with pytest.raises(ValueError, match="no trusted model digest"):
        resolve(reader())


def test_refuses_a_record_of_another_run(resolve, reader, client):
    record = json.loads(client._object(BUCKET, RECORD, None)[1])
    record["receipt"]["run_id"] = "train-2"
    client.seed(BUCKET, RECORD, json.dumps(record).encode())
    with pytest.raises(ValueError, match="different owner"):
        resolve(reader())


def test_trusts_only_the_bucket_of_the_project(resolve, reader):
    """Loading a model runs its code, so a record in any other bucket proves nothing."""
    with pytest.raises(ValueError, match="no trusted model digest"):
        resolve(reader("other-ml"))

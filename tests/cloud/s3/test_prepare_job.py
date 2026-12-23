"""ml task prepare --profile runs dataset.py in a SageMaker Processing job."""

import json
import os
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest
import yaml
from test_workflow import Services

from machine_learning_lib.backends.cloud import container
from machine_learning_lib.cli import main

SCRIPT = '''
import pandas as pd


def prepare(uri: str, price_max: float = 9.0):
    """Cheap products."""
    print("reading", uri)
    rows = pd.DataFrame({"price": [float(i % 7) for i in range(40)]})
    rows["row_id"] = [f"r{i:02}" for i in range(40)]
    rows["partition"] = ["train"] * 24 + ["validation"] * 8 + ["test"] * 8
    if price_max < 0:
        raise ValueError("No product is that cheap")
    return rows[rows["price"] <= price_max].assign(label=rows["price"] * 2 + 1)
'''
MARKER = """
project_name: units
images:
  cpu: {base: ml-cpu, repository: example-cpu, receipt: image.json}
profiles:
  local: {backend: local}
  cloud:
    backend: sagemaker
    region: us-east-1
    role_arn: arn:aws:iam::123456789012:role/Training
    s3_prefix: s3://example-ml/units
    image: cpu
    instance_type: ml.m5.large
    instance_count: 1
    timeout_seconds: 300
    max_concurrent_jobs: 1
"""
IMAGE = {
    "schema_version": 1,
    "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/example-cpu@sha256:" + "1" * 64,
    "base_digest": "sha256:" + "2" * 64,
    "runtime_digest": "3" * 64,
    "package_digest": None,
    "package_versions": {},
    "catalog": [],
    "device": "cpu",
}


class Processing:
    """Run the container's entry point in this process, with only the job's own settings."""

    def __init__(self, monkeypatch, message):
        self.monkeypatch, self.message = monkeypatch, message
        self.jobs, self.states = {}, ["InProgress", None]

    def create_processing_job(self, **body):
        with self.monkeypatch.context() as patch:
            patch.setattr(os, "environ", {**os.environ, **body["Environment"]})
            arguments = body["AppSpecification"]["ContainerArguments"]
            try:
                with redirect_stdout(sys.stderr):  # The job's log, not the command's result.
                    failed = container.main(arguments) != 0
            except Exception:  # noqa: BLE001 - the interpreter would exit with an error
                failed = True
        self.jobs[body["ProcessingJobName"]] = body, "Failed" if failed else "Completed"

    def describe_processing_job(self, *, ProcessingJobName):
        _, final = self.jobs[ProcessingJobName]
        response = {"ProcessingJobStatus": self.states.pop(0) or final}
        if self.message.is_file():
            response["ExitMessage"] = self.message.read_text()
        return response


@pytest.fixture
def services(client, monkeypatch, tmp_path):
    from machine_learning_lib.backends.cloud import aws, prepare

    test = Services(client)
    test.training = Processing(monkeypatch, tmp_path / "message")
    monkeypatch.setattr(aws, "session", lambda region: test)
    monkeypatch.setattr(prepare, "MESSAGE", tmp_path / "message")
    monkeypatch.setattr(prepare, "time", SimpleNamespace(sleep=lambda seconds: None))
    return test


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "units"
    root.mkdir()
    (root / "mlproject.yaml").write_text(MARKER)
    (root / "image.json").write_text(json.dumps(IMAGE))
    (root / "dataset.py").write_text(SCRIPT)
    return root


@pytest.fixture
def run(root, capsys):
    def run(*options, code=0):
        actual = main(["task", "prepare", "--project", str(root), "--uri", "s3://rows/", *options])
        output = capsys.readouterr()
        assert actual == code, output.err
        return json.loads(output.out) if code == 0 else output.err

    return run


def test_job_saves_the_same_dataset_as_this_computer(services, run, client):
    result = run("--profile", "cloud", "--price-max", "3")
    ((body, _),) = services.training.jobs.values()
    assert result["parameters"] == {"uri": "s3://rows/", "price_max": 3.0}
    assert sum(result["rows"].values()) == 24
    folder = "s3://example-ml/units/datasets/dataset_"
    assert result["source"]["uri"].startswith(folder)
    assert run("--price-max", "3") == result == run("--profile", "local", "--price-max", "3")
    assert len(services.training.jobs) == 1
    assert body["AppSpecification"]["ImageUri"] == IMAGE["image_uri"]
    assert body["StoppingCondition"] == {"MaxRuntimeInSeconds": 300}
    cluster = body["ProcessingResources"]["ClusterConfig"]
    assert (cluster["InstanceType"], cluster["InstanceCount"]) == ("ml.m5.large", 1)
    saved = [key for _, key in client.versions if "/prepared-" in key]
    assert len(saved) == 3
    records = [json.loads(client._object("example-ml", key, None)[1]) for key in saved]
    assert all(record["script"] == SCRIPT for record in records)


def test_a_model_with_shared_settings_uses_its_own_s3_folder(services, run, root, client):
    """The job gets settings that the library in an earlier image can read."""
    (root / "mlproject.yaml").unlink()
    shared = yaml.safe_load(MARKER)
    del shared["project_name"]
    shared["profiles"]["cloud"]["s3_prefix"] = "s3://example-ml"
    shared["models"] = {"units": {"project_name": "shop-units", "s3_folder": "units"}}
    (root.parent / "mlproject.yaml").write_text(yaml.safe_dump(shared))
    (root / "image.json").rename(root.parent / "image.json")
    result = run("--profile", "cloud")
    assert result["source"]["uri"].startswith("s3://example-ml/units/datasets/dataset_")
    assert run() == result
    (key,) = {key for _, key in client.versions if key.endswith("request.json")}
    assert key.startswith("units/projects/shop-units/prepare/")
    sent = yaml.safe_load(json.loads(client._object("example-ml", key, None)[1])["marker"])
    assert "models" not in sent and sent["project_name"] == "shop-units"


def test_failure_shows_the_error_of_the_script(services, run, client):
    error = run("--profile", "cloud", "--price-max", "-1", code=2)
    (name,) = services.training.jobs
    assert "No product is that cheap" in error and name in error
    assert not [key for _, key in client.versions if "datasets/" in key]


def test_a_job_stopped_by_its_time_limit_names_the_setting(services, run):
    services.training.states = ["Stopped"]
    assert "timeout_seconds" in run("--profile", "cloud", code=2)


def test_refuses_before_paying_for_a_job(services, run, root, client):
    assert "profile" in run("--profile", "missing", code=2)
    # SageMaker cannot see the folders of this computer.
    (root / "dataset.py").write_text(SCRIPT.replace("uri: str", "uri: str, model: str"))
    error = run("--profile", "cloud", "--model", "../first/train-1", code=2)
    assert "../first/train-1" in error and "s3://" in error
    (root / "dataset.py").write_text(SCRIPT)
    services.images = False
    assert "Missing pinned ECR image" in run("--profile", "cloud", code=2)
    (root / "image.json").unlink()
    assert "image receipt" in run("--profile", "cloud", code=2)
    assert not services.training.jobs and not client.versions


def test_job_refuses_a_changed_request(services, run, client):
    put = client.put_object

    def replaced(**request):
        response = put(**request)
        if request["Key"].endswith("request.json"):
            body = json.loads(request["Body"])
            body["script"] = "raise SystemExit"
            client.seed(request["Bucket"], request["Key"], json.dumps(body).encode())
        return response

    client.put_object = replaced
    assert "differs" in run("--profile", "cloud", code=2)


def test_request_matches_the_sdk(services, run):
    pytest.importorskip("boto3")
    import boto3
    from botocore.validate import validate_parameters

    run("--profile", "cloud")
    ((body, _),) = services.training.jobs.values()
    service = boto3.client(
        "sagemaker", region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b"
    ).meta.service_model
    validate_parameters(body, service.operation_model("CreateProcessingJob").input_shape)
    assert all(len(value) <= 256 for value in body["Environment"].values())

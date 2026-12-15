"""Build a trusted synthetic CPU receipt without contacting any AWS service."""

import json
import os

import pytest
import yaml

import machine_learning_lib as ml

MODEL = "example.baseline"


@pytest.fixture
def cloud(example_project, monkeypatch, tmp_path):
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    local = ml.validate(MODEL, project=example_project)
    catalog = [
        {k: row[k] for k in ("kind", "name", "path")}
        for row in ml.components(project=example_project)
        if not row["builtin"]
    ]
    receipt = {
        "schema_version": 1,
        "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/example-cpu@sha256:" + "1" * 64,
        "base_digest": "sha256:" + "2" * 64,
        "runtime_digest": "3" * 64,
        "package_digest": local["package_digest"],
        "package_versions": local["package_versions"],
        "catalog": catalog,
        "device": "cpu",
    }
    (example_project / "cpu.json").write_text(json.dumps(receipt))
    marker = example_project / "mlproject.yaml"
    data = yaml.safe_load(marker.read_text())
    data["images"] = {
        "cpu": {
            "base": "ml-cpu@sha256:" + "2" * 64,
            "repository": "example-cpu",
            "receipt": "cpu.json",
        }
    }
    data["profiles"]["remote"] = {
        "backend": "sagemaker",
        "region": "us-east-1",
        "role_arn": "arn:aws:iam::123456789012:role/ExampleTraining",
        "s3_prefix": "s3://example-ml/runs",
        "image": "cpu",
        "instance_type": "ml.m5.large",
        "instance_count": 1,
        "timeout_seconds": 300,
        "max_concurrent_jobs": 1,
    }
    marker.write_text(yaml.safe_dump(data))
    return example_project, local, receipt


class MemoryObjects:
    """One immutable revision per key with controllable service failures."""

    def __init__(self):
        self.data = {}
        self.written = []
        self.reads = []
        self.interrupt = None

    def put(self, key, data):
        if key.endswith(self.interrupt or "\0"):
            raise OSError("interrupted upload")
        if key in self.data:
            if self.data[key][1] != data:
                raise ValueError("immutable object conflict")
        else:
            self.written.append(key)
            self.data[key] = (f"v{len(self.written)}", data)
        return self.data[key][0]

    def get(self, key, revision=None):
        self.reads.append((key, revision))
        actual, data = self.data[key]
        if revision is not None and actual != revision:
            raise ValueError("unknown object revision")
        return data

    def keys(self, prefix):
        return sorted(key for key in self.data if key.startswith(prefix))


@pytest.fixture
def objects():
    return MemoryObjects()

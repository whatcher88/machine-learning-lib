"""The YAML preview is offline and validates the target separately from this host."""

import json
import subprocess
import sys
from copy import deepcopy

import pytest

import machine_learning_lib as ml


def test_preview_validates_target_without_reserving_or_using_sdk(cloud):
    root, local, receipt = cloud
    plan = ml.validate("example.baseline", project=root, profile="remote", request_id="demo")
    assert plan["backend"] == "sagemaker"
    assert plan["cloud"]["image_uri"] == receipt["image_uri"]
    assert plan["cloud"]["runtime_digest"] == "3" * 64
    assert plan["fingerprints"]["scoring"] == local["fingerprints"]["scoring"]
    assert plan["fingerprints"]["membership"] == local["fingerprints"]["membership"]
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "machine_learning_lib",
            "validate",
            "example.baseline",
            "--profile",
            "remote",
            "--request-id",
            "demo",
            "--show-resolved",
            "--json",
        ],
        cwd=root,
        check=False,
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == plan
    assert not (root / ".ml/results.duckdb").exists()
    assert "cloud" not in ml.validate("example.baseline", project=root)
    assert plan["resources"]["timeout_seconds"] == 300


def test_stale_image_is_rejected_before_dispatch(cloud):
    root, _, original = cloud
    assert original["catalog"]
    for key, value in [
        ("package_digest", "0" * 64),
        ("catalog", []),
        ("package_versions", {}),
        ("image_uri", original["image_uri"].split("@")[0] + ":latest"),
        ("image_uri", original["image_uri"].replace("us-east-1", "eu-west-1")),
        ("base_digest", "sha256:" + "4" * 64),
        ("device", "cuda"),
    ]:
        (root / "cpu.json").write_text(json.dumps({**original, key: value}))
        with pytest.raises(ValueError, match=key):
            ml.validate("example.baseline", profile="remote", project=root)
    assert not (root / ".ml/results.duckdb").exists()


def test_request_binds_the_actual_snapshot_and_plan(cloud):
    from machine_learning_lib.backends.cloud.request import TrainingRequest

    root, _, receipt = cloud
    plan = ml.validate("example.baseline", project=root, profile="remote", request_id="test id")
    first = TrainingRequest.from_plan(plan, run_id="train-1", attempt=1)
    assert first.job_name == TrainingRequest.from_plan(plan, run_id="train-1", attempt=1).job_name
    retry = TrainingRequest.from_plan(plan, run_id="train-2", attempt=2, retry_of=first.run_id)
    assert retry.job_name != first.job_name
    assert first.prefix == "projects/example/runs/train-1/"
    assert first.image_uri == receipt["image_uri"]
    assert first.input_sha256 == plan["snapshot"]
    assert str(root) not in first.model_dump_json()
    first.verify(plan)
    changed = deepcopy(plan)
    changed["trainer"]["seed"] += 1
    with pytest.raises(ValueError, match="plan"):
        first.verify(changed)
    with pytest.raises(ValueError):
        TrainingRequest.from_plan(plan, run_id="../another", attempt=1)


def test_evaluation_requires_frozen_model_staging(cloud):
    root, _, _ = cloud
    trained = ml.run("example.baseline", project=root)
    with pytest.raises(ValueError, match="SageMaker.*frozen model"):
        ml.validate(
            "example.baseline",
            project=root,
            profile="remote",
            task="evaluate",
            source=trained.run_id,
        )
    assert len(ml.list_runs(project=root)) == 1


def test_retry_requires_a_distinct_parent(cloud):
    from machine_learning_lib.backends.cloud.request import TrainingRequest

    root, _, _ = cloud
    plan = ml.validate("example.baseline", project=root, profile="remote")
    with pytest.raises(ValueError, match="retry_of"):
        TrainingRequest.from_plan(plan, run_id="train-2", attempt=2)
    with pytest.raises(ValueError, match="retry_of"):
        TrainingRequest.from_plan(plan, run_id="train-2", attempt=2, retry_of="train-2")

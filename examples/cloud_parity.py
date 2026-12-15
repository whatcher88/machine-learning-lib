"""Prepare a synthetic project or compare two imported runs. No cloud calls."""

import argparse
import json
import math
import re
from pathlib import Path
from shutil import copytree, ignore_patterns

import pandas as pd
import yaml

import machine_learning_lib as ml
from machine_learning_lib.artifacts import build_wheel
from machine_learning_lib.backends.cloud.build import TargetLock

MODEL = "example.baseline"
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/example"


def prepare(root, account_id, region):
    if not re.fullmatch(r"[0-9]{12}", account_id) or not re.fullmatch(
        r"[a-z]+-[a-z]+-[0-9]+", region
    ):
        raise ValueError("Expected a 12-digit AWS account and a commercial AWS region")
    copytree(FIXTURE, root, ignore=ignore_patterns(".ml", "__pycache__", ".DS_Store"))
    marker = root / "mlproject.yaml"
    config = yaml.safe_load(marker.read_bytes())
    config["project_name"] = "ml-lib-parity"
    config["profiles"]["remote"] = {
        "backend": "sagemaker",
        "region": region,
        "role_arn": f"arn:aws:iam::{account_id}:role/ml-lib-parity",
        "s3_prefix": f"s3://ml-lib-parity-{account_id}-{region}/rehearsal",
        "image": "cpu",
        "instance_type": "ml.m5.large",
        "instance_count": 1,
        "timeout_seconds": 300,
        "max_concurrent_jobs": 1,
    }
    config["images"] = {
        "cpu": {
            "base": f"{account_id}.dkr.ecr.{region}.amazonaws.com/ml-lib-base:cpu",
            "repository": "ml-lib-parity",
            "receipt": "images/cpu.json",
        }
    }
    marker.write_text(yaml.safe_dump(config, sort_keys=False))
    project = ml.project(root)
    baseline = project.run(MODEL, profile="local", request_id="parity-local")
    wheel = build_wheel(root, "example_ml", cache_dir=root / ".ml/wheels")
    wheelhouse = root / ".ml/wheelhouse"
    wheelhouse.mkdir()
    (wheelhouse / wheel.filename).write_bytes(wheel.data)
    plan = ml.inspect_run(baseline.run_id, project=root)["plan"]
    if wheel.sha256 != plan["package_digest"]:
        raise ValueError("Consumer changed after the local fit")
    evidence = {
        "run_id": baseline.run_id,
        "metrics": dict(baseline.metrics),
        "input_sha256": plan["snapshot"],
        "package_digest": wheel.sha256,
        "filename": wheel.filename,
    }
    (root / ".ml/baseline.json").write_text(json.dumps(evidence, indent=2))
    return {"project": str(root), **evidence}


def lock_consumer(root, base_digest, baseline):
    """Generate a consumer lock only after the base release has a verified digest."""
    config = yaml.safe_load((root / "mlproject.yaml").read_bytes())
    exports = [
        {key: entry[key] for key in ("kind", "name", "path")}
        for entry in ml.components(project=root)
        if not entry["builtin"]
    ]
    filename = baseline["filename"]
    target = TargetLock.model_validate_json(
        json.dumps(
            {
                "schema_version": 1,
                "base_image": config["images"]["cpu"]["base"] + "@" + base_digest,
                "device": "cpu",
                "extras": ["aws"],
                "wheels": {filename: baseline["package_digest"]},
                "consumer": {"package": "example_ml", "filename": filename, "catalog": exports},
            }
        )
    )
    path = root / "images/cpu.lock.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x") as stream:
        stream.write(target.model_dump_json(indent=2))
    return {"review_target": str(path), "target_digest": target.digest}


def compare(root, run_id, baseline):
    local = ml.get_run(baseline["run_id"], project=root)
    remote = ml.get_run(run_id, project=root)
    plan = ml.inspect_run(run_id, project=root)["plan"]
    if (
        remote.backend != "sagemaker"
        or remote.template != MODEL
        or remote.task != "train"
        or plan["snapshot"] != baseline["input_sha256"]
        or plan["package_digest"] != baseline["package_digest"]
    ):
        raise ValueError("Expected a SageMaker fit of the same project wheel and synthetic data")
    if local.metrics.keys() != remote.metrics.keys() or any(
        not math.isclose(value, remote.metrics[key], rel_tol=1e-12, abs_tol=1e-12)
        for key, value in local.metrics.items()
    ):
        raise ValueError("Local and remote metrics differ")
    predictions = remote.table("predictions").sort_index()
    pd.testing.assert_frame_equal(
        local.table("predictions").sort_index(), predictions, rtol=1e-12, atol=1e-12
    )
    return {
        "matched": True,
        "run_id": run_id,
        "rows": len(predictions),
        "metrics": dict(remote.metrics),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--account-id", required=True)
    setup.add_argument("--region", default="us-east-1")
    commands.add_parser("lock").add_argument("--base-digest", required=True)
    commands.add_parser("compare").add_argument("--run-id", required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    if args.command == "prepare":
        result = prepare(root, args.account_id, args.region)
    else:
        baseline = json.loads((root / ".ml/baseline.json").read_bytes())
        if args.command == "lock":
            result = lock_consumer(root, args.base_digest, baseline)
        else:
            result = compare(root, args.run_id, baseline)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

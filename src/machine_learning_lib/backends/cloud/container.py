"""SageMaker entry point for training and preparing in a preinstalled, digest-pinned consumer image."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ...config._schema import Tracking
from ...results import ResultStore
from ...tracking import WandbTracker, publish, sync_runs
from . import aws
from .build import training_inputs
from .objects import read_inputs
from .outputs import publish_outputs
from .prepare import run_request
from .s3 import S3ArtifactStore, S3Source
from .sagemaker import launcher_inputs
from .worker import execute


@contextmanager
def _credentials(clients, config):
    """Read an optional raw API key with the training role only during publication."""
    if not config.secret_arn:
        yield
        return
    value = clients.client("secretsmanager").get_secret_value(SecretId=config.secret_arn)
    previous = os.environ.get("WANDB_API_KEY")
    try:
        os.environ["WANDB_API_KEY"] = value["SecretString"].strip()
        yield
    finally:
        if previous is None:
            os.environ.pop("WANDB_API_KEY", None)
        else:
            os.environ["WANDB_API_KEY"] = previous


def _track(clients, settings, results, run_id):
    if not settings:
        return "disabled"
    config = Tracking.model_validate(settings)
    try:
        with _credentials(clients, config):
            tracker = WandbTracker(entity=config.entity, project=config.project)
            return publish(results, tracker, run_id)["status"]
    except Exception:  # noqa: BLE001 - publication is recoverable from the verified completion
        # Provider errors can include connection details. Leave the committed run available.
        return "pending"


def train(environment) -> dict:
    """Publish the completion first so tracking retries never have to repeat a fit."""
    clients = aws.session(environment["ML_REGION"])
    store = S3ArtifactStore(clients.client("s3"), s3_prefix=environment["ML_S3_PREFIX"])
    inputs = launcher_inputs(store, environment)
    job = inputs.request
    with TemporaryDirectory(prefix="ml-training-") as temp:
        root = Path(temp)
        results = ResultStore(root / "worker.duckdb", job.project_name)
        manifest = job.prefix + "manifest.json"
        if manifest in store.keys(manifest):
            source = S3Source(store, project_name=job.project_name)
            (row,) = sync_runs(results, source, run_id=job.run_id)
            if row["status"] != "imported":
                raise ValueError("Existing training completion failed verification")
            plan = results.get_plan(job.run_id)
        else:
            plan, data = read_inputs(store, inputs)
            snapshot = root / "snapshot.parquet"
            snapshot.write_bytes(data)
            lock, wheel = training_inputs()
            execute(
                job,
                plan,
                snapshot,
                image_uri=environment["ML_IMAGE_URI"],
                lock=lock,
                wheel=wheel,
                store=results,
            )
            publish_outputs(store, inputs, results)
        tracking = _track(clients, plan.get("tracking"), results, job.run_id)
        return {"run_id": job.run_id, "tracking": tracking}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a verified SageMaker payload")
    parser.add_argument("action", choices=["train", "prepare"])
    action = parser.parse_args(argv).action
    result = train(os.environ) if action == "train" else run_request(os.environ)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

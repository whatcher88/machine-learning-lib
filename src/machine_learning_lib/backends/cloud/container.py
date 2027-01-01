"""SageMaker entry point for training and preparing in a preinstalled, digest-pinned consumer image."""

import argparse
import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ...config._schema import Tracking
from ...data.parquet import cached_file
from ...results import ResultStore
from ...tracking import WandbTracker, publish, start, sync_runs
from . import aws
from .build import training_inputs
from .objects import read_inputs
from .outputs import publish_outputs
from .prepare import run_request
from .s3 import S3ArtifactStore, S3Source
from .sagemaker import launcher_inputs
from .worker import board_file, execute

_log = logging.getLogger(__name__)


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


class _Tracking:
    """Report one attempt from inside its job. Tracking never decides the job's outcome."""

    def __init__(self, clients, settings, results, run_id):
        self.config = Tracking.model_validate(settings) if settings else None
        self.clients, self.results, self.run_id = clients, results, run_id
        self.tracker = None

    def _call(self, action):
        if self.config is None:
            return "disabled"
        try:
            with _credentials(self.clients, self.config):
                if self.tracker is None:
                    self.tracker = WandbTracker(
                        entity=self.config.entity, project=self.config.project
                    )
                return action(self.results, self.tracker, self.run_id)
        except Exception as exc:  # noqa: BLE001 - the run is recoverable without tracking
            # Provider errors can include connection details. Leave the committed run available.
            _log.warning("Run %s is not tracked yet (%s)", self.run_id, type(exc).__name__)
            return "pending"

    def start(self):
        self._call(start)

    def finish(self):
        return self._call(lambda *args: publish(*args)["status"])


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
            tracking = _Tracking(
                clients, results.get_plan(job.run_id).get("tracking"), results, job.run_id
            )
        else:
            plan, data = read_inputs(store, inputs)
            snapshot = root / "snapshot.parquet"
            snapshot.write_bytes(data)
            board = board_file(
                plan,
                snapshot,
                lambda uri: cached_file(uri, client=clients.client("s3"), cache_dir=root),
            )
            lock, wheel = training_inputs()
            tracking = _Tracking(clients, plan.get("tracking"), results, job.run_id)
            try:
                execute(
                    job,
                    plan,
                    snapshot,
                    image_uri=environment["ML_IMAGE_URI"],
                    lock=lock,
                    wheel=wheel,
                    store=results,
                    board=board,
                    on_start=tracking.start,
                )
            except BaseException:
                tracking.finish()
                raise
            publish_outputs(store, inputs, results)
        return {"run_id": job.run_id, "tracking": tracking.finish()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a verified SageMaker payload")
    parser.add_argument("action", choices=["train", "prepare"])
    action = parser.parse_args(argv).action
    result = train(os.environ) if action == "train" else run_request(os.environ)
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

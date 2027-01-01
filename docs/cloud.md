# Milestone 4 · Cloud execution

A project can select SageMaker through the same YAML used by local training. Start with a [synthetic offline preview](#try-an-offline-preview) or [prepare a real rehearsal](#prepare-a-live-parity-check). The [installed-wheel test](../tests/cloud/s3/test_workflow.py) runs the training entry point with provider doubles, restores the outputs into a fresh project and checks the predictions. The [live CPU run](checkpoint.md#milestone-4-cpu-parity) matched the local result. The commands below describe how to repeat that rehearsal.

| Operation | Effect |
|---|---|
| `ml validate MODEL --profile remote --show-resolved --json` | Offline planning. Verifies one local Parquet file, the consumer distribution, image receipt and resource settings. |
| `ml image build --profile remote --json` | Local Docker build with a reviewed lock and preloaded base. Saves inspection evidence in `.ml/images/`. |
| `ml image push --profile remote --json` | Publishes to ECR and writes a receipt only after verifying the registry digest and image config. |
| `ml submit MODEL --profile remote --request-id ID --dry-run --json` | Reads AWS identity, bucket owner, region and versioning, execution role, pinned ECR image and existing attempt. Checks the configured tracker. No staging, job creation or remote writes. |
| `ml submit MODEL --profile remote --request-id ID --json` | Stages immutable inputs and submits or recovers one attempt. A new job incurs charges. |
| `ml run MODEL --profile remote --request-id ID --json` | Submits, waits for completion and imports the result into DuckDB. |
| `ml task prepare --profile remote ...` | Runs the project's `dataset.py` in one Processing job, waits and prints the dataset's `source`. Incurs charges. See [prepared datasets](../README.md#prepare-a-dataset-once-and-train-several-configs). |
| `ml sync --profile remote --run-id RUN_ID --json` | Imports one verified result or reports pending. Use `--template MODEL --task train` instead of `--run-id` to scope discovery. |

Use the same request ID and unchanged inputs to reconnect after a lost response. Record the returned run ID. Use `--retry-failed` with the original request ID only to start a new attempt after failure or cancellation. The new run records its parent. For a project with several remote profiles, always supply the intended profile when reconnecting.

## Prepare a live parity check

Use Python 3.11. Install the library with the `aws` extra in a dedicated environment. For a checkout, install the [core lock](../requirements/py311-test.lock) first, then install the [AWS overlay](../requirements/py311-aws.lock) in a separate pip invocation. It selects the version of python-dateutil supported by botocore. Use the same versions to build the base.

From the repository root, the following steps run **only a local fit**. Set `ACCOUNT_ID` to the intended 12-digit account ID. The [preparation script](../examples/cloud_parity.py) creates a new project, records a local reference in `.ml/baseline.json` and retains the consumer wheel. It never provisions infrastructure, sends data to AWS or fabricates an image receipt.

```sh
python -m pip install -r requirements/py311-test.lock
python -m pip install -r requirements/py311-aws.lock
python -m pip install --no-build-isolation --no-deps .
python -m pip check
export ML_PROJECT="$(mktemp -d)/parity"
python examples/cloud_parity.py --project "$ML_PROJECT" prepare --account-id "$ACCOUNT_ID" --region us-east-1
```

Review `mlproject.yaml` before any provider operation. The proposed setup uses a separate versioned bucket, a dedicated execution role, private ECR repositories for the base and project images, one `ml.m5.large`, a 300-second runtime limit and concurrency one. The runtime limit does not set a monetary budget. Keep other projects' data and roles out of this rehearsal.

1. Set `AWS_PROFILE` for SDK credentials on the submission host. The CLI's `--profile remote` selects YAML compute settings. The role account and bucket owner must match the caller. Ensure the execution role can read the staged inputs, pull the image and publish outputs and logs. The caller needs provider read access, staging and submission permissions and permission to pass the execution role. A dry run cannot prove write permissions, execution role access, quota availability or runtime compatibility.
2. Prepare a trusted, preloaded Linux amd64 Python 3.11 [training base](../docker/README.md) with the pinned library, AWS SDK and their complete dependency closure. Obtain its real registry digest from the reviewed base release. Set `BASE_DIGEST` to that value including `sha256:`. Create and inspect the consumer lock before the offline Docker build.
3. For tracking while the job runs, include W&B in the image and install it on the submission host. Configure `tracking.provider: wandb`, the entity and a same-account, same-region Secrets Manager ARN in `tracking.secret_arn`. Required tracking checks access before staging and requires this reference. Give the execution role access to that secret. Its value is a raw W&B key. The job then opens the W&B run before the fit and completes it on success or failure. Without `secret_arn`, `ml submit` warns, and `ml sync` sends the run from this computer. A job that fails is then missing from W&B. Keep the key out of YAML, images and request metadata. Tracking is disabled in the generated rehearsal.

```sh
python examples/cloud_parity.py --project "$ML_PROJECT" lock --base-digest "$BASE_DIGEST"
ml image build --profile remote --json
```

**Publication requires registry write access.** After authorizing publication and authenticating Docker to the intended ECR registry, publish and check the exact digest. The generated project uses `images/cpu.lock.json` and `images/cpu.json`. Use `--target` for a different reviewed lock on both build and push. Build accepts `--wheelhouse` for dependencies outside the default `.ml/wheelhouse/`.

```sh
ml image push --profile remote --json
ml validate example.baseline --profile remote --show-resolved --json
ml submit example.baseline --profile remote --request-id parity-cloud --dry-run --json
```

**Paid test.** Review the dry-run identity and limits and obtain the job budget before proceeding. Submit once and set `RUN_ID` to the returned `run_id`. Use `ml job cancel "$RUN_ID" --profile remote --json` to stop a live attempt. A wait timeout leaves the provider job running.

```sh
ml submit example.baseline --profile remote --request-id parity-cloud --json
ml job status "$RUN_ID" --profile remote --json
ml job logs "$RUN_ID" --profile remote --json
ml job wait "$RUN_ID" --profile remote --timeout 1200 --json
ml sync --profile remote --run-id "$RUN_ID" --json
python examples/cloud_parity.py --project "$ML_PROJECT" compare --run-id "$RUN_ID"
```

The comparison checks the snapshot, consumer package, metrics and keyed predictions against the local baseline at absolute and relative tolerance 1e-12. Check for `Completed` before sync and `imported` or `refreshed` before comparison. Repeat sync from a fresh copy of the project without its original database. Disconnect and inspect the saved run offline. Reload the model on a host matching the Linux training runtime and retained dependencies.

## Python workflow

```python
import machine_learning_lib as ml

project = ml.project()
options = dict(profile="remote", request_id="parity-cloud")
preview = project.submit("example.baseline", dry_run=True, **options)
print(preview["account_id"], preview["image_uri"], preview["timeout_seconds"])
```

After approval, use either the CLI above or the equivalent Python calls.

```python
job = project.submit("example.baseline", **options)
print(job.run_id, job.provider_job_id)
status = project.run_handle(job.run_id, profile="remote").wait(timeout=1200)
if status.status == "Completed":
    row, = project.sync(profile="remote", run_id=job.run_id)
    if row["status"] in {"imported", "refreshed"}:
        print(project.get_run(job.run_id).metrics)
```

The module-level equivalents are `ml.submit`, `ml.run_handle`, `ml.sync` and `ml.get_run`. Use `ml.build_image(profile="remote")` and `ml.push_image(profile="remote")` for the separate build and release steps. Use `ml.run("example.baseline", **options)` to submit and wait in one call. The same profile supports `task="cross_validation"` with a separate request ID. Cloud evaluation of a frozen model remains unsupported. A leaderboard accepts only local runs by default. Set `budget: {backend: any}` to rank local and synced remote runs together, or `sagemaker` for remote runs only. Neither can set `runs_per_agent`, because remote jobs do not share a store. Use `--no-leaderboard` for remote experiments on a template with a local-only budget.

The worker publishes a verified completion before contacting W&B. If publication fails, sync the run and use `ml publish RUN_ID --json` to recover tracking without another fit. A synchronous run with required tracking reports an error if the imported result still lacks confirmation.

## Try an offline preview

Start with the Python 3.11 environment from the [quickstart](../README.md#try-the-local-fixture). Run these commands from the repository root. They use a fresh copy of the synthetic project. The [profile overlay](../tests/fixtures/sagemaker.yaml) and the image URI below contain example identifiers only.

```sh
export ML_PROJECT="$(mktemp -d)/example"
cp -R tests/fixtures/example "$ML_PROJECT"
python - <<'PY'
import json
from pathlib import Path

import yaml
import machine_learning_lib as ml

root = ml.project().root
local = ml.validate("example.baseline")
exports = [
    {key: item[key] for key in ("kind", "name", "path")}
    for item in ml.components()
    if not item["builtin"]
]
overlay = yaml.safe_load(Path("tests/fixtures/sagemaker.yaml").read_text())
marker = root / "mlproject.yaml"
settings = yaml.safe_load(marker.read_text())
settings["profiles"].update(overlay["profiles"])
settings["images"] = overlay["images"]
marker.write_text(yaml.safe_dump(settings))
receipt = {
    "schema_version": 1,
    "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/example-cpu@sha256:" + "1" * 64,
    "base_digest": "sha256:" + "2" * 64,
    "runtime_digest": local["runtime_digest"],
    "package_digest": local["package_digest"],
    "package_versions": local["package_versions"],
    "catalog": exports,
    "device": "cpu",
}
(root / "cpu.json").write_text(json.dumps(receipt))
PY
ml validate example.baseline --profile remote --task cross_validation --request-id preview-cv --show-resolved --json
```

The result includes the target in `cloud.image_uri`, the image runtime and consumer wheel digests, the resource limits and two forward folds. The preview creates no run. In a real project the image builder must produce the receipt from the installed image. The synthetic values above exercise the contract only.

## Contracts between the adapters

| Boundary | Producer | Consumer and check |
|---|---|---|
| [ImageReceipt](../src/machine_learning_lib/backends/cloud/images.py) | Image builder, from a clean interpreter in the pinned image | Validation compares repository, region, device, base digest when pinned, wheel, package versions and consumer exports. The training worker verifies the retained wheel and installed lock. |
| [TrainingRequest](../src/machine_learning_lib/backends/cloud/request.py) | Submission backend, after allocating a run ID | The worker checks the plan and snapshot digests. The project, request ID and attempt determine a stable provider job name. A reconnect uses the same attempt. A new fit after failure needs a new run ID, the next attempt number and the failed run ID in `retry_of`. |
| [ArtifactStore and Inputs](../src/machine_learning_lib/backends/cloud/objects.py) | A trusted project store with create-once keys and revision reads | The submitter stages the plan and Parquet bytes before the request. A repeated write of identical bytes returns the existing revision. Conflicting bytes must fail. |
| [Completion and CloudSource](../src/machine_learning_lib/backends/cloud/outputs.py) | The training worker, from a committed run | Sync checks sizes, checksums, owner, table membership and row counts before the DuckDB import. The manifest is published last. Repeated sync reads metadata and any new findings. |

The worker and the importing database preserve the attempt number and parent even when the previous run is on another machine. Where prior history exists it must match. A malformed completion for one run leaves it pending. The reader checks its input plan to exclude unrelated templates and tasks, then continues syncing the remaining runs. If neither record is readable, sync reports the unresolved ID and imports no data for it.

For a [leaderboard file with a `metrics` block](experiments.md#a-file-with-a-metrics-block), the rows can come from two places. When the leaderboard's `dataset.source.uri` names the same file as the config's, the job uses the config's rows. Otherwise the leaderboard's must be an S3 address, which the job reads. Any other local file is refused before anything is staged. The role of the job needs to list and read that S3 address, and the image must be built with a version of the library that reads such a file.

A job also scores the [segments](experiments.md#a-file-with-a-metrics-block) of that file, and its run brings its `segments` table back. A results database with scores by segment still opens, reads and writes with an older library, because the table is an addition and the database version is the same.

An image built before the library had scores by segment still runs a leaderboard with segments. It leaves them out: the run comes back without a `segments` table and is ranked. [`ml segments`](experiments.md#read-the-scores-by-segment) then scores it from its saved predictions, if every metric of the leaderboard is built in. When the leaderboard lists a metric of the project, only a new run gives its scores by segment, so rebuild the image first. A run with folds and a metric that selects a threshold, such as `recall_at_1pct_fpr`, also needs a new run.

An image built before leaderboards had a `metrics` block cannot run one. The job fails before the fit when the leaderboard lists `bias` or `wape`, or has a `where`. Otherwise the job can finish, and its result is refused when it comes back (`Sync manifest mismatch for request_sha256`). Nothing stops such a job before it starts, so rebuild the image before you run a leaderboard with a `metrics` block.

The current request carries the training data and plan. Cloud `evaluate` will also need a verified frozen model. Validation rejects it until that transfer is implemented. Local evaluation remains available.

All object names are relative to the profile’s bucket and prefix. Each attempt uses `projects/PROJECT/runs/RUN_ID/`.

```text
plan.json
input.parquet
request.json
table-0.parquet         # One file per table, numbered from zero
summary.json
model.tar.gz            # Training only
manifest.json
```

The store must be trusted independently of the file digests. A checksum alone cannot establish who supplied a result. Job names use a hash of the stable request identity. Keep credentials out of the request and obtain them through the execution role. See the [SageMaker training request](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateTrainingJob.html) and [S3 object revisions and conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/API/API_PutObject.html).

## Parallel assignments

The three adapters landed together on `main` in PR #16. Their tests use local doubles and the shared CPU fixture. The paths below are relative to `src/machine_learning_lib/backends/cloud/`. Follow the [parallel development plan](implementation.md#parallel-work-after-the-first-local-run) for new PRs targeting `main`.

| Branch | Implementation | Offline checks |
|---|---|---|
| `codex/m4-images` | `build/` and the top-level `docker/` directory for CPU and GPU images, build context and push adapter | The [image tests](../tests/cloud/images/) check the pinned build context, exclusions, installed exports and image receipts. See the [Docker handoff](../docker/README.md) for the launcher contract. |
| `codex/m4-s3` | `s3/` for the S3 implementation of `ArtifactStore`, discovery and versioned findings | The [storage tests](../tests/cloud/s3/) cover conditional replay, pinned revision reads, pagination, missing objects, interrupted uploads and late findings. |
| `codex/m4-sagemaker` | `sagemaker/` for the SageMaker API adapter and durable handles | The [job tests](../tests/cloud/sagemaker/) check reconnection, job identity, concurrency, timeouts, logs and cancellation. |

The [public workflow tests](../tests/cloud/s3/test_workflow.py) exercise the CLI, Python API, submission checks, training entry point, W&B recovery and verified sync. The [SDK checks](../tests/cloud/sagemaker/test_sdk.py) use botocore service models and stubbed responses. Run `python -I -W error -m pytest -q tests/contracts tests/cloud` with the installed wheel and copied tests outside the checkout.

### Why these boundaries

Fortify separates CPU and GPU images and stages a configuration for each job in `fortify_machine_learning/backends/sagemaker.py`. PC Factory resolves a project image for its distribution job in `src/pcfactory/sagemaker.py`. This library shares the training entry point and keeps the image choice in the project profile. Both paths verify the consumer wheel used for custom components. Legacy artifact translation and distribution logic stay with the eventual consumer migrations.

### Exit checks

Run `python -I -W error -m pytest -q tests/cloud` against an installed wheel and a copy of the tests outside the checkout. The offline checks compare seeded metrics within 1e-12, keyed predictions, fold records and isolated model reload. Keep [the release gates](implementation.md#release-gates) in effect. The [verified CPU run](checkpoint.md#milestone-4-cpu-parity) used a single SageMaker job. The [fresh-runner check](../.github/workflows/offline-local.yml) exercises recovery using an independent synthetic run, with no credentials or cloud charges.

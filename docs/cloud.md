# Milestone 4 · Cloud execution

## What works today

A SageMaker profile can be validated with the JSON CLI and the Python API. The [offline rehearsal](../tests/cloud/test_worker.py) runs the same training and cross-validation code as the local backend in a separate interpreter. It uses a synthetic image receipt, a retained consumer wheel, one Parquet snapshot and an in-memory object store. It needs no AWS credentials.

Cloud validation currently needs a single Parquet file. A profile must include the region, execution role, S3 prefix and concurrency limit shown in the [example configuration](design.md#project-discovery-and-compute-profiles). Update older SageMaker profiles with these fields before opening the project. The image receipt is checked when that profile is selected. Local projects without cloud settings continue to work unchanged.

The rehearsal verifies the request, the installed runtime, the selected rows and the completed results. It does not build a Docker image, test IAM permissions, submit a SageMaker job or publish to W&B. The [remaining integration work](#parallel-assignments) covers those boundaries.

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

## Boundaries shared by the parallel sessions

| Boundary | Producer | Consumer and check |
|---|---|---|
| [ImageReceipt](../src/machine_learning_lib/backends/cloud/images.py) | Image builder, from a clean interpreter in the pinned image | Validation compares repository, region, device, base digest when pinned, wheel, package versions and consumer exports. The training worker verifies the retained wheel and installed lock. |
| [TrainingRequest](../src/machine_learning_lib/backends/cloud/request.py) | Submission backend, after allocating a run ID | The worker checks the plan and snapshot digests. The project, request ID and attempt determine a stable provider job name. A reconnect uses the same attempt. A new fit after failure needs a new run ID, the next attempt number and the failed run ID in `retry_of`. |
| [ArtifactStore and Inputs](../src/machine_learning_lib/backends/cloud/objects.py) | A trusted project store with create-once keys and revision reads | The submitter stages the plan and Parquet bytes before the request. A repeated write of identical bytes returns the existing revision. Conflicting bytes must fail. |
| [Completion and CloudSource](../src/machine_learning_lib/backends/cloud/outputs.py) | The training worker, from a committed run | Sync checks sizes, checksums, owner, table membership and row counts before the DuckDB import. The manifest is published last. Repeated sync reads metadata and any new findings. |

The worker and the importing database preserve the attempt number and parent even when the previous run is on another machine. Where prior history exists it must match. A malformed completion for one run leaves it pending. The reader checks its input plan to exclude unrelated templates and tasks, then continues syncing the remaining runs. If neither record is readable, sync reports the unresolved ID and imports no data for it.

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

Start each branch at the same tested `codex/m4-integration` commit. Keep shared contract changes with integration. Each branch can run its tests with local doubles. The shared fixture uses CPU, a single worker and a small Parquet file. The following paths are relative to `src/machine_learning_lib/backends/cloud/`. Each owner adds tests under the corresponding subdirectory of `tests/cloud/` and uses an independent worktree and cache.

| Branch | Owns | First independent proof |
|---|---|---|
| `codex/m4-images` | `build/` and the top-level `docker/` directory for CPU and GPU images, build context and push adapter | Build offline from pinned wheels. Exclude data and credentials. Emit a receipt from inside the image and reject a missing category, stale wheel or wrong target. |
| `codex/m4-s3` | `s3/` for the S3 implementation of `ArtifactStore`, discovery and versioned findings | Reuse [the object tests](../tests/cloud/test_objects.py). Prove conditional replay, pinned revision reads, pagination, missing objects, interrupted uploads and late findings. |
| `codex/m4-sagemaker` | `sagemaker/` for the SageMaker API adapter and durable handles | Reconcile by job name before submitting, preserve IDs on disconnect, enforce timeout and concurrency, expose logs and recover failures and cancellation. |

Run `python -I -W error -m pytest -q tests/contracts tests/cloud` against the installed wheel and copied tests. Return the branch, base and handoff commit, verification output and any shared interface needed by the adapter. Keep the synthetic overlay free of credentials. Use a local double for every provider operation in this stage.

Integration owns configuration, public API, CLI, the shared worker and store contracts, optional dependencies, CI and the end-to-end rehearsal. Wire the adapters into `ml image`, `ml.submit`, `ml.run_handle` and scoped cloud sync. Verify provider access and tracking before dispatch. Test the container’s W&B publication and retry without a second fit. The existing competition budget supports local execution only. Use an explicit opt-out for cloud experiments on a local board.

### Why these boundaries

Fortify separates CPU and GPU images and stages a configuration for each job in `fortify_machine_learning/backends/sagemaker.py`. PC Factory resolves a project image for its distribution job in `src/pcfactory/sagemaker.py`. This library shares the training entry point and keeps the image choice in the project profile. Both paths verify the consumer wheel used for custom components. Legacy artifact translation and distribution logic stay with the eventual consumer migrations.

### Exit checks

Run `python -I -W error -m pytest -q tests/cloud` against an installed wheel and a copy of the tests outside the checkout. The offline checks compare seeded metrics within 1e-12, keyed predictions, fold records and isolated model reload. Keep [the release gates](implementation.md#release-gates) in effect. Milestone 4 still requires one explicitly authorized, budgeted SageMaker training job, the same comparison against local results, and offline recovery on another machine.

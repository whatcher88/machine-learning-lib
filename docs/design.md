# A shared declarative ML library

**Design proposal for review · v0.14**

The examples specify the proposed public API. [Implementation plan](implementation.md) covers the delivery sequence and acceptance tests. [Component contracts](components.md) defines what each extension implements.

An experiment should start with a question a project can answer. For example, **if we replace PC Factory’s first classifier, does the final 14-day forecast improve?** An agent can change the classifier in YAML, train it, run the existing forecast with two frozen downstream models, and compare the result against a baseline. A person can reproduce that run from Python.

Fortify supplies the execution model. Each project supplies its data semantics, custom components and definition of a win. The library owns reproducibility, training, scoring and recording the comparison. **Use a dataset abstraction** so every trainer, evaluator and agent agrees on exactly which rows and columns it may use.

[Example run](#one-experiment) · [Projects](#project-discovery-and-compute-profiles) · [Outputs](#what-each-task-saves) · [Artifacts](#calibration-and-postprocessing-artifacts) · [Serving](#serving-a-model-with-custom-components) · [DuckDB](#local-results-in-duckdb) · [Agent queries](#how-agents-retrieve-results) · [Data](#dataset-and-training-policy) · [Extensions](#registering-a-project-and-its-components) · [Neural networks](#neural-networks) · [Segments](#segment-evaluation) · [Ranking](#ranking-and-tracking) · [Agent skills](#agent-skills) · [AWS](#running-on-aws) · [Build checklist](#build-checklist)

## One experiment

**Every managed run executes one task.** `ml.run("sales14.trees")` means `ml.run("sales14.trees", task="train")`. Python and the CLI default to `train`. To cross-validate the same model, pass `task="cross_validation"`. The YAML stays the same.

| Question | Where to specify it |
|---|---|
| Which operation should execute? | The `task` argument or `--task` flag. Omit it for `train` |
| Which resources should it use? | Top-level `profile` in each template, naming a profile defined in `mlproject.yaml` |
| How does one fit work? | `trainer` configures training filters, sampling, optimization and seed |
| What should each task produce? | `tasks.<name>` holds that task’s settings and `outputs` |
| Where do results compete? | Top-level `leaderboard` applies to every task. [See aggregation and ranking](#leaderboard-rules) |

The PC Factory example predicts whether a product will sell at a branch in the next 14 days. A forecast postprocessor feeds the classifier’s probability into the existing funnel while holding the other two models fixed. The evaluator measures mean absolute error (MAE) in units across all eligible rows, including zero forecasts. This scoring rule and the parameters below are proposals.

```yaml
# templates/sales14.baseline.yaml
schema_version: 1
model_name: sales14.baseline
profile: local
leaderboard:
  name: sales14-dev
  enabled: true
problem: binary

dataset:
  source:
    name: parquet
    uri: "data/sales14/v3/rows.parquet"
  key:
    - fecha
    - producto_id
    - sucursal_id
  label:
    condition: "next14d_cantidad > 0"
    horizon_days: 14
  features:
    - precio_publico
    - last7d_cantidad_norm
  context:
    - next14d_cantidad
    - gerencia
    - is_pan
  filters:
    - "sucursal_id != '11'"
  train_period: "fecha >= '2025-01-01' and fecha < '2025-10-01'"
  test_period: "fecha >= '2025-10-01' and fecha < '2025-11-01'"
  split:
    method: time_based
    time_col: fecha
    validation_start: "2025-09-01"

pipeline:
  preprocessors:
    - columns:
        - precio_publico
        - last7d_cantidad_norm
      steps:
        - name: imputer
          parameters:
            strategy: median
        - name: standard_scaler
  estimator:
    name: logistic_regression
    parameters:
      C: 1.0

calibration:
  name: platt
  fit_on: calibration
  window_days: 28
  scope: global

postprocessors:
  - name: forecast
    parameters:
      bundle: sales14_frozen_v2

trainer:
  seed: 42
  filters:
    train: []
    eval: []
  sampling: null
  strategy:
    optimize: units_mae
    direction: min
    tie_break:
      - auc_pr

evaluation:
  metrics:
    - name: auc_pr
      input: probability
    - name: forecast_metrics
  segments:
    - sucursal_id
    - gerencia

tasks:
  train:
    score_on: test
    outputs:
      training_history: true
      feature_importance:
        method: native
        top_k: 20
  cross_validation:
    folds: 4
    splitter: forward_time
    gap_days: 14
    outputs:
      table_format: csv
      predictions: true
  tune:
    cv: cross_validation
    trials: 3
    search:
      pipeline.estimator.parameters.C:
        - 0.1
        - 1.0
        - 10.0
    outputs:
      training_history: selected
  validation_curves:
    cv: cross_validation
    parameter: pipeline.estimator.parameters.C
    values:
      - 0.1
      - 1.0
      - 10.0
  feature_selection:
    cv: cross_validation
    min_features: 1
    step: 1
  learning_curves:
    cv: cross_validation
    fractions:
      - 0.5
      - 1.0
    report_at: 1.0
  time_learning_curves:
    cv: cross_validation
    window_days:
      - 60
      - 90
    report_at: 90
  adversarial_validation:
    log_to_leaderboard: false
  evaluate:
    score_on: test
    log_to_leaderboard: false
  calibrate:
    score_on: test
  postprocess:
    score_on: test
```

`pipeline` holds the feature transforms and the estimator. `calibration` and `postprocessors` sit beside it because each is [saved and versioned separately](#calibration-and-postprocessing-artifacts). Schema version 1 still accepts both keys nested under `pipeline` and normalizes them. Declaring a key in both places is a validation error.

`cv: cross_validation` reuses the fold plan from the same template. Each task owns its outputs. The search space here contains three logistic regression settings. A tree template would tune a parameter such as `depth` instead. For learning curves, `report_at` fixes the point to score on test before fitting begins. It must match one of the listed fractions or windows. `evaluate`, `calibrate` and `postprocess` receive a source run ID or predictor URI at invocation.

The frozen bundle declares its downstream inputs, class mapping and target scale. The reader supplies extra prediction-time fields by product, branch and date through `inference_context`. Only the two listed features enter the classifier. The forecast component applies routing once and emits units. The observed quantity `next14d_cantidad` is available for labels, fitting an optional [forecast correction](#correcting-pc-factory-forecasts) and evaluation. It never enters prediction.

### Reuse a model definition

`extends` accepts a single relative path or an ordered list. Here the first parent supplies the baseline recipe. A second, partial file adds the evaluation settings shared by the tree experiments.

```yaml
# templates/branch-report.yaml
evaluation:
  segments:
    - sucursal_id
    - gerencia
    - is_pan
```

```yaml
# templates/sales14.trees.yaml
extends:
  - sales14.baseline.yaml
  - branch-report.yaml
model_name: sales14.trees
profile: local
leaderboard:
  name: sales14-dev
  enabled: true
pipeline:
  estimator:
    name: catboost_classifier
    parameters:
      iterations: 500
      depth: 8
      learning_rate: 0.05
tasks:
  train:
    score_on: test
    outputs:
      feature_importance:
        method: native
        top_k: 20
  cross_validation:
    folds: 4
    splitter: forward_time
    gap_days: 14
    outputs:
      table_format: csv
      predictions: true
```

`extends` shares the model recipe (`problem`, `dataset`, `pipeline`, `calibration`, `postprocessors`, `trainer` and `evaluation`). Each runnable template declares its own `model_name` and `profile`. A partial parent like `branch-report.yaml` is only usable through `extends`. Task settings, outputs and leaderboard membership are local to that template. The library never copies `profile`, `tasks` or `leaderboard` from a parent. A missing profile is a validation error, even when the parent specifies one.

Resolve parent paths relative to the declaring file. Visit parents left to right, then apply the child. Merge maps recursively. Later scalars and whole lists win, including the segment list above. Changing a component’s `name` replaces the entire component, so CatBoost drops logistic regression’s `C`. Use `null` to clear an optional field. Treat conflicting changes to required fields as validation errors when the resolved recipe is invalid.

Apply shared ancestors once, reject cycles and missing paths, and show the winning source of each field in `--show-resolved`. Store the ordered parent digests with the resolved recipe. Translate Fortify’s `@parent.yaml` at import.

### Run from Python or the CLI

```python
import machine_learning_lib as ml

# Equivalent to ml.run("sales14.trees", task="train")
result = ml.run("sales14.trees")
print(result.task, result.profile, result.backend)  # train, local, local
print(result.predictor_uri, result.metrics["test/units_mae"])
with ml.load(result.predictor_uri, isolated=True) as predictor:
    print(predictor.input_schema)
print(ml.leaderboard("sales14-dev").compare(result.run_id))

cv = ml.run("sales14.trees", task="cross_validation")
print(cv.table("folds"))  # Reads the four rows from the project database
assert cv.model_uri is None

# Keep this cloud experiment in the run history and skip the local competition.
cloud_cv = ml.run(
    "sales14.trees",
    task="cross_validation",
    profile="cpu-small",
    log_to_leaderboard=False,
)
```

```bash
ml validate sales14.trees --show-resolved
ml run sales14.trees --json
ml run sales14.trees --task cross_validation --json
ml run sales14.trees --task cross_validation --profile cpu-small --no-leaderboard --json
ml leaderboard sales14-dev --source wandb --json
ml leaderboard sales14-dev --task cross_validation --json
```

The local `train` and `cross_validation` calls each add one row to `sales14-dev`. The `task` column distinguishes one test score from the mean of four models scored on those same test rows. The cloud example opts out for that invocation because this competition has a local compute budget. Its fold table, W&B record and DuckDB sync remain available.

## Project discovery and compute profiles

The project’s root file lists the available resources for the repository. Each template selects one of these named profiles. The caller can override that choice for a single invocation.

```yaml
# mlproject.yaml at the root of the consuming repository
project_name: pcfactory
templates: templates/
leaderboards: leaderboards/
components:
  package: pcfactory_ml
tracking:
  provider: wandb
  required: true
results:
  provider: duckdb
  path: .ml/results.duckdb
images:
  cpu:
    base: machine-learning-lib-cpu:1.0.0
    repository: pcfactory-ml-cpu
    receipt: images/cpu.json
  torch-gpu:
    base: machine-learning-lib-gpu:1.0.0
    repository: pcfactory-ml-gpu
    receipt: images/torch-gpu.json
profiles:
  local:
    backend: local
    workers: 2
  cpu-small:
    backend: sagemaker
    region: us-east-1
    role_arn: arn:aws:iam::123456789012:role/ExampleTraining
    s3_prefix: s3://example-ml/runs
    max_concurrent_jobs: 1
    device: cpu
    instance_type: ml.m5.2xlarge
    instance_count: 1
    image: cpu
    timeout_seconds: 1800
  gpu:
    backend: sagemaker
    region: us-east-1
    role_arn: arn:aws:iam::123456789012:role/ExampleTraining
    s3_prefix: s3://example-ml/runs
    max_concurrent_jobs: 1
    device: cuda
    instance_type: ml.g5.xlarge
    instance_count: 1
    image: torch-gpu
    timeout_seconds: 3600
```

**A profile names a backend and its resources.** The template’s `profile: local` resolves to `profiles.local` here, which uses the local backend with two workers. Both `cpu-small` and `gpu` use SageMaker with different instances, images and timeouts. Switching the profile selects the whole set of resources together.

The identifiers above are examples. Each image receipt contains the resolved ECR digest, the base digest, package versions, runtime and wheel digests, exported components and device. A local profile needs no image. See the [offline preview](cloud.md#try-an-offline-preview) for a working fixture.

`components.package` is the Python import path for this project's [custom components](#registering-a-project-and-its-components). Set it once in the project root. Projects using only built-ins can omit `components`.

### Multiple projects in one repository

Use one marker per independently configured ML project. A project can contain many model templates. Create a separate marker when datasets, tracking ownership, component permissions or storage need separate defaults.

```text
retail/
  pyproject.toml
  src/pcfactory_ml/
  projects/
    sales14/
      mlproject.yaml
      templates/
      leaderboards/
      .ml/results.duckdb
    returns/
      mlproject.yaml
      templates/
      .ml/results.duckdb
```

From a project directory, discovery walks upward. From the repository root, select the project explicitly. The library never chooses the first child directory it finds. A missing selection reports candidate paths. Two projects may both have a template called `baseline`. Give them unique `project_name` values so their S3 prefixes and W&B projects stay distinct.

```bash
ml run sales14.trees --project projects/sales14
```

```python
import machine_learning_lib as ml

sales = ml.project("projects/sales14")
result = sales.run("sales14.trees")
with sales.load(result.predictor_uri, isolated=True) as predictor:
    print(predictor.input_schema)
```

Project handles bind a root, registry and result store without changing process-wide state. Share the installed Python package across projects. Resolve templates, datasets and DuckDB paths from their own marker directories.

### How a task is selected

1. Find the project using an explicit `project=` or `--project` path, then `ML_PROJECT`, then the nearest `mlproject.yaml` walking up from the working directory. Resolve paths relative to that root.
2. Choose the task supplied by the caller, defaulting to `train` in both Python and the CLI. Load its registered implementation and read only its settings from `tasks`. Omitted options use that task’s built-in defaults. Report missing required options and unknown task names before dispatch.
3. Read the template’s required `profile`. Use `profile=` or `--profile` when supplied, then resolve the chosen name in `mlproject.yaml`. Resolve the [logging flag](#leaderboard-rules). Reject unknown profiles, incompatible backends and, for competition entries, leaderboard budget violations.
4. Show the effective task, profile, backend, resources, leaderboard and outputs with `ml validate sales14.trees --show-resolved`. Validation accepts the same task and profile flags as execution. Record those choices in the task result for reproducibility.

## What each task saves

**A task decides how many times to call the trainer and which outputs to save.** The trainer handles one fit in memory. The library persists the task result. This follows Fortify’s `TaskResult` and `persist()` pattern. Four-fold cross-validation fits four pipelines and returns one results table. A separate `train` run fits the model that a consumer can load. `calibrate` and `postprocess` refit one output stage for that model without touching it.

**Local tasks write their results to [one DuckDB database](#local-results-in-duckdb). Cloud tasks write files to S3.** Both store the resolved configuration and summary, including status, metrics, dataset and split fingerprints, code and package versions, execution settings and output checksums. On S3 these records are `resolved.yaml` and `summary.json`. In DuckDB they belong to the run row. W&B receives the metrics and output references.

### The task result contract

The task implementation produces a `TaskResult` in memory. The caller receives a `RunResult` after persistence. It contains `run_id`, `task`, `profile`, `backend`, `status`, `metrics`, `artifacts`, `model_uri`, `predictor_uri` and the selected point when applicable. The output tables remain in storage until requested by name.

| Task | Main result | Required task-specific outputs on S3 | Training diagnostics |
|---|---|---|---|
| `train` | One fitted pipeline, its declared output stages and their scores | `model.tar.gz`, `predictor.json`, `model_card.json`, plus `calibration.tar.gz` and `postprocessing.tar.gz` when declared | One fit |
| `calibrate` | A new calibration for a frozen model and the recomposed scores | `calibration.tar.gz`, `predictor.json`, plus `postprocessing.tar.gz` when a learned step is refitted or its input contract changes | None. Read the source run’s history |
| `postprocess` | A new postprocessor list for a frozen model and calibration, and the recomposed scores | `postprocessing.tar.gz`, `predictor.json` | None. Read the source run’s history |
| `cross_validation` | Fold scores, mean and spread | `folds.csv` | Each fold |
| `split` | The three artifacts of a bundled run, converted without fitting, and matching scores | `model.tar.gz`, `predictor.json`, plus the stage archives the bundle contained | None. Read the source run’s history |
| `evaluate` | Scores for an existing predictor or replayable predictions | `metrics.csv` and a source reference in the summary | Read the source run’s history |
| `tune` | Selected trial, parameters and test mean | `trials.csv`, `folds.csv` | Selected trial or all trials |
| `validation_curves` | Best value and curve | `curve.csv`, `folds.csv` | Selected point or all points |
| `learning_curves`, `time_learning_curves` | Selected fraction or time window | `curve.csv`, `folds.csv` | Selected point or all points |
| `feature_selection` | Selected features and elimination path | `selection.csv`, `folds.csv` | Selected subset or all subsets |
| `adversarial_validation` | Distribution shift diagnostics | `diagnostics.csv` | Diagnostic fits where supported |

Every scored task has final `metrics`, such as `test/units_mae`. These are distinct from `training_history`, the sequence of optimization measures such as per-iteration training loss and early-stopping validation loss. A task still returns its scores when its estimator has no iterative history.

- For tasks that fit models, `outputs.training_history` accepts `false` (off), `selected` (the reported point’s fits) or `all`. `true` is shorthand for `selected`. For CV, selected means all folds. Store `point_id`, `fold`, `step`, `split`, `metric` and `value` in `training_history`. Discard unselected histories unless `all` was requested.
- `outputs.feature_importance` selects a method and optional `top_k` per fit. `scope` accepts `selected` or `all` and defaults to `selected`. Store feature name, method, scale, value, rank, point and fold. Aggregate only matching features and methods with explicit coverage. A standalone `evaluate` cannot recreate fit history.
- `outputs.predictions` and segment reports describe scored rows. For searches, retain test details only for the selected point. Optional S3 tables use their logical names with the requested format. Every output has a status and a reason if unavailable. Missing required outputs prevent a successful result.

```python
import machine_learning_lib as ml

result = ml.run("sales14.baseline", task="tune")
print(result.metrics["test/units_mae"])
print(result.table("trials"))
print(result.table("folds"))
if "training_history" in result.artifacts:
    print(result.table("training_history"))
```

### Loading models locally and from S3

**Managed local training stores each model in `.ml/results.duckdb`.** The archive format is always `model.tar.gz` (a gzip-compressed tar). Local training stores the complete archive in DuckDB and returns a `duckdb://` URI. Cloud training writes the archive to S3. Sync copies those exact bytes into DuckDB for offline use. A managed run creates a standalone file on explicit export, for example `ml export train-017 model`. Developers can also [save a direct fit](python.md#save-and-reload-a-standalone-file) without creating a run. Loading an existing file or S3 URI directly leaves the local database unchanged.

Only `train` returns a newly fitted `model_uri`. `split` re-saves an existing fit once when it [converts a bundled archive](#calibration-and-postprocessing-artifacts). `train`, `calibrate`, `postprocess` and `split` each return a `predictor_uri` naming the model, calibration and postprocessing that the run scored. **Load the predictor to predict.** `ml.load` refuses a model URI whose run also recorded output stages and names the predictor URI. `ml.load_model` loads the bare pipeline deliberately and returns the estimator’s own outputs. A local run resolves from the selected project’s DuckDB database. A cloud run resolves from S3 with the caller’s AWS access. Both [loading modes](#serving-a-model-with-custom-components) accept the same locations. These examples assume a prepared Python environment and trusted records for the archives.

```python
from pathlib import Path
import machine_learning_lib as ml

trained = ml.run("sales14.trees")
local = ml.load(trained.predictor_uri)
exported = ml.load(Path("exports/train-017/predictor.json"))
remote = ml.load("s3://example-bucket/projects/pcfactory/runs/train-017/predictor.json")
ml.sync(profile="cpu-small", run_id="train-017")
cached = ml.load(ml.get_run("train-017").predictor_uri)
bare = ml.load_model(trained.model_uri)
```

The last three examples assume an existing export or cloud run. Accept local paths, `file://`, `duckdb://results/<run_id>/<key>` and `s3://`, where the key is `predictor`, `model`, `calibration` or `postprocessing`. A `predictor.json` on disk or S3 names its parts by digest and resolves them beside itself or through the project’s trusted records. `ml export train-017 predictor` writes that file and the archives it names into one directory. Resolve relative paths from the project root. Validate each digest, format version, binding and the prediction dependencies before loading a trusted artifact. Report an absent local artifact, unavailable S3 object or missing adapter explicitly. The loader never starts training. Local lookup uses the project identity stored in the database.

### Inside `model.tar.gz`

**Version 1 packages the entire consumer wheel used for training.** Every project that declares `components.package` includes those exact bytes, even when only an evaluator uses project code. This preserves helper imports and package data without having to infer which files prediction will need. Projects using only built-ins can omit `components.package` and ship no consumer wheel.

```text
model.tar.gz
  manifest.json       # Format, serializer, component identities and file hashes
  schema.json         # Input order, types, class map and output meaning
  environment.lock    # Python, ML library and inference dependencies
  model.pkl           # Fitted pipeline for a joblib-backed model
  packages/
    pcfactory_ml-1.0.0-py3-none-any.whl
```

For `sales14.trees`, the fitted pipeline contains the imputer, scaler and classifier. The calibrator and the forecast step are [separate artifacts](#calibration-and-postprocessing-artifacts). The wheel supplies every project implementation used at prediction time, including `ForecastFunnelStep`. The two frozen downstream predictors and their routing policy travel as assets of the postprocessing artifact. For a neural network, the adapter saves architecture parameters, weights and fitted transform state in its own format. The wheel supplies the network class. History, feature importance, the model card and evaluation reports remain separate run outputs.

**Build once and reuse.** Before fitting, build or retrieve the consumer wheel from the exact package inputs. Use the same bytes for every fold and trial. A template-only change reuses the wheel. Changing a packaged source file, category import, build configuration or target platform invalidates the relevant cache entry. A report-only task such as cross-validation still returns no model archive.

### Calibration and postprocessing artifacts

**Status.** Proposed in v0.14. The code at this revision still writes the calibrator and postprocessors into `model.tar.gz`. The [migration checklist](implementation.md#milestone-5--separate-calibration-and-postprocessing-artifacts) lists the code changes and tests.

**Each output stage is its own small archive.** A calibration can be refitted every few days as scores drift. A decision threshold is a business choice. Neither change retrains the model or rewrites `model.tar.gz`. The [stage boundaries](#what-belongs-in-the-pipeline) explain what each archive holds.

```text
calibration.tar.gz
  manifest.json       # Kind, binding, component identities and file hashes
  calibration/        # Global and group mappings, routing field, policy and fit evidence

postprocessing.tar.gz
  manifest.json
  postprocessors/0/   # Parameters and any learned state for each step, in order
  postprocessors/1/
  assets/             # Frozen downstream models and routing policy
```

Both use the same verified container as the model archive, with a `kind` in the manifest. They carry no wheel and no environment lock. Each records the component identities, serializer versions and wheel digest it needs, and these must match the model archive it is composed with. New fitted state or parameters need only a new stage artifact. New calibrator or postprocessor code needs a new wheel and therefore a `train` run.

**Each stage artifact declares what it is valid for.** Composition checks the binding before any prediction.

| Artifact | Bound to | Reason |
|---|---|---|
| Calibration | The model archive digest, the score field and the fitted class order | A mapping fitted on one model’s scores says nothing about another model |
| Postprocessing with fixed steps only | The output contract it consumes: problem, class order, positive class, units, scale, required fields and whether the probability is calibrated | A 0.30 cutoff on a calibrated probability keeps its meaning when the calibration is refreshed |
| Postprocessing with a learned step | That contract plus the exact model and calibration digests it was fitted on | A unit correction learned from one set of forecasts cannot follow different forecasts |

**Version by digest. Link by run.** An artifact’s version is its SHA-256. Artifacts contain no run ID or timestamp, so the same fitted state or the same cutoff always produces the same bytes. A learned stage stores its fit evidence with its state: window, row and class counts, key fingerprint and snapshot digest. `predictor.json` names one composition by content.

```json
{
  "schema_version": 1,
  "model": "<model-digest>",
  "calibration": "<calibration-digest>",
  "postprocessing": "<postprocessing-digest>",
  "inference_context": ["gerencia"],
  "outputs": {"problem": "binary", "fields": ["probability", "raw_probability", "value"]}
}
```

The example abbreviates the digests and the output schema. `calibration` and `postprocessing` are `null` when the predictor has no such stage. The SHA-256 of this file is the **predictor digest**. Every scoring run records it. The run also records which artifacts it produced and which it reused from its source run, so lineage reads from the run records.

| Run | Task | Model | Calibration | Postprocessing | Source run |
|---|---|---|---|---|---|
| `train-017` | `train` | `m1` new | `c1` new | `p1` new | — |
| `cal-031` | `calibrate` | `m1` | `c2` new | `p1` | `train-017` |
| `post-004` | `postprocess` | `m1` | `c2` | `p2` new | `cal-031` |

Here `p1` has only fixed steps and its contract is unchanged, so rebuilding it after the recalibration yields the same bytes and the same digest. A reused artifact is referenced by digest and never copied. On S3 each run prefix holds only what that run produced, plus `predictor.json`. The completion manifest lists reused artifacts with their digest and source run, and sync fetches any that are absent locally. A digest is trusted for one kind only when a completed run of this project produced an artifact of that kind with that digest.

**Existing archives stay valid and are never rewritten.**

1. A bundled archive, written before this change with stages inside it, loads as one predictor with identical outputs. Its record names the archive as the model with layout `bundled` and no separate stages. Version 1 release manifests keep deploying and rolling back.
2. A bundled predictor accepts no separate calibration or postprocessing. One digest must never mean both the whole predictor and the model alone.
3. `ml run <template> --task split --source <run_id>` converts a bundled run without fitting. It copies the transform and estimator state, wheel and lock into a new model archive, writes the embedded stage state into the two stage artifacts, and requires equal keyed predictions and metrics on the source run’s scored rows. The model gets a new digest once. After that, recalibration and threshold changes need no further model archive. A `split` run never enters a leaderboard.
4. An archive that recorded no calibrator and no postprocessors already is a plain model and composes without conversion.
5. New `train` runs always write the separate layout. Keep one saved bundled fixture per codec generation in the [compatibility gate](implementation.md#release-gates).

### Serving a model with custom components

**Choose where prediction runs.** Both modes verify every artifact the predictor names, check the bindings and compose the stages in the same order. Both expose the same input schema, prediction methods and keyed outputs. Neither changes the caller’s Python environment.

| Call | Where the model runs | When to use it |
|---|---|---|
| `ml.load(uri)` | In the caller’s process. Checks the locked runtime and installed wheel identity. Never installs packages or starts a worker | A prepared service or compatible Python session |
| `ml.load(uri, isolated=True)` | In a library-managed worker. Prepares or reuses a private environment and loads the model once per worker | An editable checkout, a notebook or a comparison of historical builds |

For example, after editing a custom transform, a notebook can still score a batch with yesterday’s implementation.

```python
with ml.load(previous_run.predictor_uri, isolated=True) as predictor:
    predictions = predictor.predict(batch.X, context=batch.inference_context)
    print(predictor.input_schema)
```

The handle forwards batches to its worker. Exiting the block or calling `close()` stops the worker. Subsequent loads can reuse the prepared environment, keyed by the locked runtime digest and the consumer wheel digest. Each load restores its own fitted state. Even changing only a packaged evaluator creates a new environment when the wheel bytes change. Keep training-only imports out of prediction and their dependencies in optional extras.

**Verify before either mode runs project code.** Check each archive digest against an independently trusted run record for experiments or an approved [release manifest](#production-releases) for deployment. Verify each internal manifest, the assets, wheel and runtime requirements. The model archive’s lock and wheel define the environment for all three artifacts. A path or checksum inside the archive alone cannot establish trust. Isolation separates Python dependencies. It provides no guarantee that arbitrary code is safe to run. [Python pickle](https://docs.python.org/3/library/pickle.html#what-can-be-pickled-and-unpickled) · [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)

If the active environment differs, the default loader reports the required identities and suggests `isolated=True`. Sync and inspection only read or copy data. For offline prediction, sync the model and retain either a matching environment or the interpreter and locked dependencies needed to [prepare one](implementation.md#loading-in-an-isolated-worker). The archive supplies the project wheel.

#### Production releases

**Deploy a release ID.** A release manifest binds one approved predictor to one inference runtime image. It names the model archive and any calibration and postprocessing artifacts by URI and digest. Store it outside the archives in a trusted, immutable release store. The model archive carries the fitted pipeline and project wheel. The stage artifacts carry their fitted state and assets. The image supplies Python, the shared library and locked inference dependencies. Several models can use the same image.

```json
{
  "schema_version": 2,
  "release_id": "sales14-004",
  "run_id": "cal-031",
  "predictor_sha256": "<predictor-digest>",
  "model": {
    "uri": "s3://example-bucket/projects/pcfactory/runs/train-017/model.tar.gz",
    "sha256": "<model-digest>"
  },
  "calibration": {
    "uri": "s3://example-bucket/projects/pcfactory/runs/cal-031/calibration.tar.gz",
    "sha256": "<calibration-digest>"
  },
  "postprocessing": {
    "uri": "s3://example-bucket/projects/pcfactory/runs/train-017/postprocessing.tar.gz",
    "sha256": "<postprocessing-digest>"
  },
  "runtime_image": "registry.example.com/ml-inference@sha256:<image-digest>"
}
```

The example abbreviates the digests. A predictor without a stage sets that entry to `null`. **Build the manifest from one completed run.** `run_id` names the run that scored this exact predictor, and the tooling copies the digests from that run’s record. Nobody combines digests by hand, so a combination that no run scored cannot be approved.

The deployment process verifies every digest, checks the image against `environment.lock` and installs the verified wheel offline in a private environment before service startup. The service calls `ml.load` once, which checks the bindings and composes the stages. It runs a frozen prediction fixture and accepts traffic only after the outputs match within the declared tolerance. Changing any digest requires a new release ID.

**A recalibration or a new cutoff is a new release that repeats the model and image digests.** Release `sales14-003` served `train-017` as trained. Release `sales14-004` above changes only the calibration entry. The service may keep the model it already holds when the model and image digests are unchanged. It still verifies the new stage artifact, recomposes and passes the fixture before switching. The fixture’s input batch stays frozen while its expected outputs belong to one predictor digest, so a new cutoff ships with new expected labels.

To roll back, redeploy the previous manifest with its original artifacts and image. Stage artifacts named by an approved release are immutable and retained, so a rollback from `sales14-004` to `sales14-003` restores the earlier calibration without rebuilding or retraining anything. Version 1 manifests, which name one bundled archive, remain deployable. [Release checks](implementation.md#verifying-a-production-release)

### Configuring optional outputs

Use `tasks.<task>.outputs` to add diagnostics or change the table format. The baseline above requests training history and the top 20 native feature importances. This child template explores different reporting settings outside the leaderboard.

```yaml
# templates/sales14.trees.report.yaml
extends: sales14.trees.yaml
model_name: sales14.trees.report
profile: local
tasks:
  train:
    score_on: test
    outputs:
      training_history: false
      feature_importance:
        method: native
        top_k: 10
      segments: true
  cross_validation:
    folds: 4
    splitter: forward_time
    gap_days: 14
    outputs:
      table_format: parquet
```

- `training_history` records per-step metrics. `feature_importance` records feature name, method, rank and value. When an estimator lacks support, record the unavailable diagnostic in the summary and preserve the trained model.
- Declaring `evaluation.segments` enables [segment reports](#segment-evaluation) for all scoring tasks. Set `outputs.segments: false` to skip that task’s report. `outputs.predictions: true` preserves row-level outputs for later analysis. Other optional diagnostics default to off. `table_format` selects CSV or Parquet for S3 and explicit exports. In DuckDB the logical table stays `folds` for both formats.
- Validate output names against the task. Reject requests to publish fold or trial models. Verify required outputs before marking the run complete. Retry partial persistence under the same run ID.

## Local results in DuckDB

**One database per consumer project.** Local tasks write directly to `.ml/results.duckdb`. Pulling a cloud run puts all its outputs in that same database, including the trained model, diagnostics and agent reports. The project keeps its YAML templates in Git and its upstream data in the declared dataset source. The results database holds the resolved inputs and dataset fingerprints needed to reproduce each attempt.

### Naming a run and its outputs

| Identifier | Example | Purpose |
|---|---|---|
| Template | `sales14.trees` | Group repeated executions of one recipe |
| Task | `cross_validation` | Identify the operation and expected outputs |
| Experiment ID | `depth-study-01` | Identify one question and its related attempts across tasks |
| Experiment label | `depth-8-comparison` | Optional human label shared across related runs |
| Run ID | `cv-017` | Identify one attempt across the library, DuckDB, S3 and W&B |
| Output key | `folds` | Select a particular result within the attempt |

Use a generated, globally unique run ID. Examples use short IDs for readability. With a fresh request ID, a command reserves a new attempt. Reusing the same request and plan returns the existing attempt. An explicit retry of a failed fit creates a new attempt in the same experiment. Reconnecting to a job or retrying a download keeps its original ID. Labels and template names can repeat freely.

**Keep `folds.csv` as the standard S3 filename.** Each cross-validation run produces one table with a row for each fold. The run ID in the path makes repeated executions distinct. An explicit standalone export includes enough context to identify it outside the project.

```text
S3     projects/pcfactory/runs/cv-017/folds.csv
S3     projects/pcfactory/runs/cv-018/folds.csv
Local  .ml/results.duckdb  →  folds WHERE run_id = 'cv-017'
Export sales14.trees__cross_validation__cv-017__folds.csv
```

The stable lookup is `(run_id, output_key)`. `ml export cv-017 folds --format csv` creates the standalone file on request. Sanitize name components, keep the complete run ID and reject accidental overwrites. A Parquet export changes the extension.

### What is stored

| Table or view | Contents |
|---|---|
| `experiments` | One row per project-scoped experiment ID with a name, hypothesis, initiating agent, optional baseline and limits, status, conclusion, selected run and next question |
| `runs` | One row per `run_id`, with a required experiment ID, project, template, task, experiment label, actor, timestamps, backend, status, resolved config, summary, fingerprints and provider IDs |
| `metrics` | One scalar per `(run_id, split, metric)`, with value, unit and direction. Includes the selected point’s fold mean and standard deviation under distinct metric names |
| `folds` | One row per `(run_id, point_id, fold)`, with split identity, counts and separate `validation_scores` and `test_scores` maps. Only the selected sweep point receives test scores |
| `trials`, `curves`, `selection`, `diagnostics` | Per-task details keyed by run ID and trial, point or step |
| `training_history`, `feature_importance`, `segments`, `predictions` | Per-step measures, feature ranks, dimension reports and optional predictions for later scoring |
| `artifacts` | One record per run and output key that the run produced. For `model`, `calibration` and `postprocessing`, record archive format, SHA-256 digest, byte length, chunk count and origin |
| `predictors` | One row per run that scored a predictor, with the predictor digest, the model, calibration and postprocessing digests, the layout and the source run |
| `artifact_chunks` | Ordered `BLOB` payloads keyed by archive digest and chunk number, shared across identical archives |
| `findings` | One row per finding ID with run ID, author, hypothesis, evidence, conclusion, next step and any superseded finding |
| `leaderboard_entries` | Read-only view with one row per opted-in run, including task, score, selected point, fold count, spread, comparison key, eligibility, rank, reference delta and tracking state |
| `sync_state` | Source manifest digest, imported revision, last successful sync and any pending or failed imports |

Load CSV and Parquet into queryable tables using the schema from the output manifest. Store JSON and YAML as structured metadata with the original text where needed for replay. Keep every archive byte-for-byte in ordered binary chunks keyed by digest and chunk number. Reuse matching content across runs. A `calibrate` run stores its new calibration and references the unchanged model by digest. A local `predictor_uri` such as `duckdb://results/cal-031/predictor` resolves via the project database. `ml.load` reassembles and verifies each archive before composing the predictor. Routine queries read metadata and metrics without retrieving model bytes. [DuckDB binary data](https://duckdb.org/docs/current/sql/data_types/blob)

### Bringing a cloud result home

```bash
ml sync --profile cpu-small --run-id cv-017 --json
ml sync --profile cpu-small --template sales14.trees --task cross_validation --json
```

```python
import machine_learning_lib as ml

ml.sync(profile="cpu-small", run_id="cv-017")
local_cv = ml.get_run("cv-017")
print(local_cv.table("folds"))
ml.sync(profile="cpu-small", run_id="train-017")
local_train = ml.get_run("train-017")
with ml.load(local_train.predictor_uri, isolated=True) as predictor:
    print(predictor.input_schema)
```

1. The cloud task writes the required outputs and requested diagnostics to its S3 run prefix. Publish `manifest.json` last with the run ID, task, schema version, output keys, object versions, sizes, row counts and checksums. A failed attempt has a failure record. An unfinished upload stays pending.
2. `ml sync` checks the manifest, imports all listed outputs and reconciles W&B tracking and agent findings by ID. Preserve the original backend, timestamps and scores. A sync creates no new training attempt or W&B run.
3. Validate schemas, checksums and counts before making the imported result visible. For four-fold validation, require four distinct expected fold IDs per completed point. Keep failed or pruned points labeled separately. Commit one run’s rows, archive chunks and sync receipt together. On failure roll back that import, preserve any previous complete copy and record the error separately.
4. Repeating a sync skips previously verified payloads. Check for later findings and tracking updates even when the file manifest is unchanged. A different payload for a finalized output under the same run ID is a conflict. Report it and preserve the verified copy. Offline queries show the last sync time and any pending sources.

For concurrent agents, coordinate database access through the library. Use a project-wide interprocess lock around short open/query-or-commit/close operations. Stage network transfers outside the lock and recheck the run ID and digest inside the transaction. Keep temporary staging private and clean it up after import or recovery. Agents can train concurrently and query completed results between commits. [DuckDB concurrency](https://duckdb.org/docs/stable/connect/concurrency.html)

## Dataset and training policy

**Projects prepare data upstream.** Version one reads an existing frame, Parquet snapshot, database relation or set of partitions. `DatasetSpec` describes how to consume it. A `DatasetSource` reads rows. A `Dataset` exposes named partitions with aligned `X`, `y`, `keys` and `context`. Only declared features enter the model. Keep amounts, actual quantities and segment fields available to evaluators.

### Reading DuckDB as a dataset

The input warehouse below is read-only and separate from the project’s writable `.ml/results.duckdb`. Keep the same input snapshot when comparing local and cloud executions.

```yaml
# Substitute for dataset.source
name: duckdb
parameters:
  database: data/warehouse-v3.duckdb
  relation: analytics.sales14_features
  read_only: true
```

Open the existing database with a read-only connection per worker. Project readers can supply a parameterized query when a view is insufficient. Project only required columns and push compatible filters down to the source. Record the database snapshot digest, relation or SQL digest and bound inputs. For SageMaker, stage a pinned copy or an equivalent Parquet export. Use the snapshot digest to identify the data used for ranking. [DuckDB Python connections](https://duckdb.org/docs/api/python/dbapi)

### Processing order

| Stage | Scope | Examples |
|---|---|---|
| `dataset.processors` | Existing rows before splitting | Map columns, cast types, normalize timestamps, check nulls and unique keys, derive a label, apply a registered deterministic row function |
| `dataset.filters` | Entire eligible population | Exclude a branch, require a mature outcome or apply a pinned upstream prediction filter |
| `dataset.train_period`, `dataset.test_period` | Select the training pool and fixed test rows at read time | Apply date conditions or read upstream assignments |
| `dataset.split` | Divide the training pool into fit and validation rows | Use a time boundary, stratified sample or grouped holdout |
| `pipeline.preprocessors` | Fit on all training rows within the current fold | Learn medians, scales and vocabularies, then transform other splits with the same state |
| `trainer.filters.train` | Estimator training rows after preprocessing | Restrict the estimator to a segment while preserving the broader vocabulary |
| `trainer.sampling` | Filtered training rows only | Random undersampling, oversampling or a registered sampler |
| `calibration` | Independent calibration predictions for each fitted model | Map raw scores to probabilities globally or by a prediction-time dimension |
| `postprocessors` | Ordered transforms after prediction | Produce forecast units, then optionally apply a frozen bias correction |
| `trainer.filters.eval` | Validation and test when each is accessed | Score the same eligible segment on each split, preserving its observed prevalence |
| `evaluation.segments` | Subsets of the scored population | Compare branches without changing the overall score |

### Multi-column labels and filters

Use one condition language for `dataset.label.condition`, dataset and trainer filters, and named segments. Fortify and PC Factory already use expression strings for labels. Start with an expression when it reads naturally. For example, a different PC Factory task could predict whether the next 14 days of sales exceed current warehouse stock.

```yaml
dataset:
  outcomes: [next14d_cantidad]
  label:
    condition: "next14d_cantidad > stock_bodega"
  filters:
    - "sucursal_id != '11'"
    - "(precio_publico > 0 and stock_bodega > 0) or is_pan == 1"
```

The label compares two columns on the same row. Declaring `outcomes` separates future sales from current stock. Without this declaration the reader protects every label input. Use `dataset.inference_context` for fields available when predicting. Keep observed values in evaluation context. The filter list combines its entries with **AND**, so branch 11 is always excluded. Among the other branches, keep a row if both price and stock are positive **or** the PAN flag is set. Parentheses make the exception's scope explicit.

For the five sample rows below, the filter runs on input columns and the label is derived on eligible rows.

| Branch | Price | Stock | PAN | Next 14 days | Keep row? | Label |
|---|---:|---:|---:|---:|---|---:|
| 11 | 10 | 3 | 1 | 5 | No | — |
| 12 | 10 | 3 | 0 | 5 | Yes | 1 |
| 12 | 10 | 3 | 0 | 3 | Yes | 0 |
| 12 | 0 | 0 | 1 | 2 | Yes | 1 |
| 12 | 10 | 0 | 0 | 2 | No | — |

Use strings throughout the public YAML. Support comparisons, membership, null checks, parentheses and `and`, `or`, `not`. Parse once, validate column names and types, then compile to parameterized DuckDB predicates or equivalent vectorized frame operations. The legacy importer can translate simple `column/op/value` rules. Record normalized expressions in the manifest.

A filter keeps only true rows. A binary label maps true to 1 and false to 0. An unknown label on an eligible row raises an error with field names and counts. Read every referenced column, even if only a rule uses it. Restrict estimator inputs to declared features. Join masks, labels and weights by unique row keys. Reject duplicate keys, empty required partitions and outcome fields used as predictors.

### Selecting train and test rows

**Keep the period rules on `dataset`.** The source identifies the physical snapshot. The periods define the experiment population shared by Parquet, DuckDB and custom readers. Changing a reader should preserve both boundaries. Pass validated period predicates to the reader for efficient scans, then verify the selected row keys against the manifest.

**The loader selects train and test. The splitter creates validation from train.** Fortify applies the shared dataset filters to both reads, adding `train_period` to one and `test_period` to the other. These conditions can refer to dates or to assignments already present in the source. The training pool includes rows that may later become validation rows.

```text
Eligible rows
├── train_period → training pool
│   ├── train task → dataset.split → fit rows + validation rows
│   └── CV task    → fold plan     → fit rows + validation rows per fold
└── test_period  → frozen test rows shared across tasks
```

For example, Fortify’s ClaroPay extract already has a column named `split`. Its values select the training pool and test set. The nested YAML block controls the validation holdout.

```yaml
dataset:
  train_period: "split == 'train'"
  test_period: "split == 'test'"
  split:
    method: random
    validation_size: 0.10
    stratify: true
    seed: 42
```

With 9,000 training-pool rows and 1,000 test rows, this gives 8,100 fit rows, 900 validation rows and the original 1,000 test rows. These counts precede any inner holdouts, training filters or sampling. The Fortify importer maps its legacy `split.test_size` to `split.validation_size` because the fraction applies to the training pool.

### What the label horizon means

`dataset.label.horizon_days: 14` means the label for date D uses outcomes from D+1 through D+14, inclusive. In the PC Factory example, September supplies validation and October supplies test. A September 16 forecast finishes on September 30 and can be validated. A September 17 forecast needs October 1 sales and would leak test information into validation.

For each forward-time boundary B, keep an earlier row only if `D + horizon_days < B`. Use the same check inside folds and calibration windows. A task gap is a minimum exclusion period. Apply the larger of the gap and horizon once. An explicit 14-day gap and a 14-day horizon leave a single 14-day gap. At the end of the snapshot, require outcomes through the forecast end date. A November 14 outcome watermark covers October 31.

Plan backwards from each validation start. For the September 1 boundary above, the last eligible calibration date is August 17. The 28-day calibration window spans July 21 through August 17, so the last estimator fit date is July 6. If a correction step is enabled, reserve its window closest to validation, then plan calibration and fit backwards again. Reserve identical windows for the uncorrected comparison. Learning-curve sizes apply to the remaining fit rows. Reject a fold with insufficient history and report the required dates.

The horizon describes how the target was constructed upstream. Use zero for an immediately observed target. For delayed labels with varying maturity, a project reader must supply per-row outcome availability. Random assignment alone cannot enforce chronological availability.

### How tasks use the training pool

- **Train.** Apply `dataset.split` once when validation is requested. A grouped holdout keeps an entity together. When validation rows are preassigned, include them in `train_period` and select them with `split.method: preassigned` and a `validation_condition` inside that pool. If calibration is requested, reserve its rows from the fit portion and remove them from the rows passed to the estimator.
- **Cross-validation and searches using CV.** Build folds from the full training pool. Skip the single validation holdout. Each model fits its own preprocessing and reserves any calibration or early-stopping rows within its fit portion. Use validation folds for selection, then score the selected models on the frozen test rows.
- **Calibrate and postprocess.** Load the frozen source predictor. Reserve only the calibration and correction rows, planned backwards from the scoring boundary as for `train`. Fit no transform and no estimator. [Stage refresh](#refreshing-calibration-or-a-decision-rule) lists the row checks.
- **Evaluate.** Read only the requested scoring partition for the frozen predictor. Reuse the original row assignments when replaying a result.

Reject overlapping train and test keys. Record rows outside both conditions, boundary exclusions and the actual key assignments in the manifest. A saved manifest can replay those assignments. Keep the test fingerprint independent of the validation method so a change in fold count leaves the scoring population verifiable.

### Balancing the fit rows

```yaml
# Separate sampling experiment with a fixed evaluation population
extends: sales14.baseline.yaml
model_name: sales14.undersampled
profile: local
tasks:
  train:
    score_on: test
trainer:
  filters:
    train:
      - "precio_publico > 0"
    eval:
      - "is_pan == 1"
  sampling:
    name: random_under
    parameters:
      minority_to_majority: 0.5
```

For 900 majority and 100 minority rows after training filters, this keeps 200 majority and 100 minority rows. The preprocessor has already learned from the full training fold. Calibration, validation and test receive zero resampling. Sampling and row weights are mutually exclusive unless the sampler declares weight alignment. Log the seed, counts and class proportions at each stage. Calibrate against representative held-out data after changing training prevalence.

This extends Fortify’s existing fit-before-sampling behavior by moving the training filter after preprocessing. Put an exclusion in `dataset.filters` if those rows must be invisible to every learned step. Translate Fortify’s `filters.evaluation` to `filters.eval`. To compare samplers, freeze both filters in a reference template and allow only `trainer.sampling` and the model name to vary. Changing the evaluation population creates a different leaderboard.

### What belongs in the pipeline

**The saved pipeline ends at the estimator.** This boundary is proposed in v0.14 and [not yet implemented](#calibration-and-postprocessing-artifacts). The pipeline holds the feature transforms and one fitted estimator and returns the estimator’s own outputs. Calibration and postprocessing are separate stages with [their own artifacts](#calibration-and-postprocessing-artifacts), because they change on a different schedule from the model. Score distributions shift, so a calibration may be refitted every few days on recent outcomes. A decision threshold is a business choice that can change while the model stays the same. For the sales example, changing the estimator leaves the declared feature transformations and forecast policy in place, and refreshing the calibration leaves the estimator alone.

One `Pipeline` owns the feature transforms and the estimator, checks the feature schema and saves their fitted state. Compose it with a [problem definition](python.md#choose-a-problem). `BinaryClassification`, `MulticlassClassification` and `Regression` validate targets and define the required estimator output. YAML selects the same definitions through `problem` and `dataset.label`. Binary targets can use a condition or a class column. Multiclass and regression use a column. A regression recipe declares target units and scale when relevant. Classification records the fitted class order and, for binary tasks, the positive class.

| Artifact | Stage | Input and output | Current checkpoint |
|---|---|---|---|
| `model.tar.gz` | Preprocessing | Raw features to named estimator features | Independent groups with sequential steps. Fit medians, means, scales and observed vocabularies inside each fold. Pass remaining columns through in input order |
| `model.tar.gz` | Estimator | Transformed features to keyed predictions | Logistic and linear regression, random forests, CatBoost, LightGBM, XGBoost, tabular MLP, FT-Transformer and project adapters. See [local models](models.md) |
| `calibration.tar.gz` | Calibration | Held-out scores and targets to a fitted probability mapping | Global and grouped Platt mappings with group support counts, fallback and retained raw predictions |
| `postprocessing.tar.gz` | Postprocessing | Named predictions plus declared inference fields to additional outputs | Ordered transforms, decision thresholds, frozen downstream assets and held-out unit correction. Preserve upstream fields |

**A predictor composes the parts, and only a predictor serves predictions.** A `Predictor` joins one pipeline with at most one calibration and one ordered list of postprocessors. Call `predictions = predictor.predict(X, context=context)` once. Select `predictions.probability` for the positive class, `predictions.probabilities` for the ordered class matrix, `predictions.value` for a regression or forecast, or `predictions.fields` for named outputs. The old `predict_all` name delegates to the same method. Classification predictors also offer `predict_proba`. With a calibration, the estimator’s probability is kept as `raw_probability` and the calibrated value is `probability`, exactly as before the split.

**What is evaluated is what is served.** Separate artifacts make it possible to combine the wrong parts. Four rules prevent that.

1. **One composition.** The same `Predictor` code applies the pipeline, then the calibration, then the postprocessors for a fresh fit, a loaded run, an isolated worker and a deployed release. No task or service applies a stage by itself.
2. **Checked bindings.** Composition verifies every artifact digest and each stage’s [binding](#calibration-and-postprocessing-artifacts) before the first prediction. A calibration fitted for another model fails here.
3. **Recorded identity.** Every scoring run stores the predictor digest and the three artifact digests of the predictor it scored. Metrics, leaderboard rows and findings refer to that identity.
4. **Released identity.** A [release manifest](#production-releases) is built from one completed scoring run and carries the same digests. Deployment recomposes from verified artifacts and must reproduce a frozen fixture before taking traffic.

The library owns the outer pipeline and the composition. A scikit-learn adapter can wrap a native estimator or compatible pipeline. The same column and output contracts apply to other frameworks. Each registered category exports its own implementations. Read the [checkpoint evidence](checkpoint.md#evidence-required-before-parallel-work) for current tests and the limits of those tests.

The trainer controls which rows each stage may fit on. Supply `train_data` for fitting and optional `stopping_data` for checkpoint selection. A predictor with `calibrator=Platt()` learns that one mapping on `calibration_data`. A learned postprocessor fits on a separate `correction_data` batch. Filters, sampling, metrics and reporting stay outside every saved artifact. [Component contracts](components.md#pipeline-components) describe where the implementations live. The stage contracts are unchanged by the split. Only the location of their saved state moves.

### What a training task runs

A user calls `ml.run`. The library builds a request for the selected task. The following Python sketch shows the proposed boundary between the built-in training task and the shared services. These imports belong to a task author. The [notebook example](#using-python-directly) uses the public convenience API.

```python
from machine_learning_lib import Task, TaskContext, TaskResult

class TrainTask(Task):
    def run(self, ctx: TaskContext) -> TaskResult:
        predictor, fit = ctx.fit(ctx.training_data())
        scored = ctx.scoring_data(ctx.options.score_on)
        predictions = predictor.predict(scored.X, context=scored.inference_context)
        report = ctx.evaluate(scored, predictions)
        return TaskResult(
            predictor=predictor,
            metrics=report.scalars,
            tables=report.tables,
            diagnostics=ctx.collect_diagnostics(fit, predictions),
        )
```

1. `training_data()` opens the training pool and reserves the requested fit, validation, calibration and correction rows. Unused optional partitions are `None`. The partition planner reserves any stopping rows before the trainer sees the fit batch.
2. `ctx.fit(data)` constructs a fresh predictor recipe, passes the partitions to the selected trainer and binds the fitted predictor for scoring. The trainer learns the transformations, filters and samples the transformed rows, fits one estimator, then fits any learned output stages on disjoint predictions. The context returns the fitted predictor and diagnostics for this fit.
3. `scoring_data()` checks the selected split and evaluation filters. `predict` uses the frozen stages. `evaluate` computes the configured metrics and segments. Diagnostic collection honors output settings.
4. The library persists the result and handles tracking. It writes the pipeline, the calibration and the postprocessors as separate archives and records the predictor digest of the composition it scored. Cross-validation repeats the fit with fresh components and returns the fold table. A search selects by validation before requesting the common test set. See the [task contracts](components.md#tasks-and-results).

### Refreshing calibration or a decision rule

**Two tasks change one output stage of a frozen model.** Each takes a source run, loads its predictor from verified artifacts and never fits a transform or the estimator. Each is an ordinary managed run with its own run ID, W&B run, findings and optional leaderboard row. The source run is its parent.

| Task | Fits | Reuses unchanged | Produces |
|---|---|---|---|
| `calibrate` | A fresh calibrator on the calibration window, using scores from the frozen model. Also refits every learned postprocessor, because its upstream changed | The model. Fixed postprocessors whose input contract is unchanged | A calibration artifact, and a postprocessing artifact when a learned step was refitted or the contract changed |
| `postprocess` | The postprocessor list declared in the template. Learned steps fit on the correction window. A list of fixed steps fits nothing | The model and the calibration. Learned steps whose upstream and policy are unchanged | A postprocessing artifact |

A child template declares the new stage and, for a refresh on new data, the newer snapshot and periods. The first example refits the calibration on a later snapshot. The second, for a Fortify binary model, changes only the action cutoff.

```yaml
# templates/sales14.trees.recal-dec.yaml
extends: sales14.trees.yaml
model_name: sales14.trees.recal-dec
profile: local
dataset:
  source:
    name: parquet
    uri: "data/sales14/v4/rows.parquet"
  train_period: "fecha >= '2025-01-01' and fecha < '2025-12-01'"
  test_period: "fecha >= '2025-12-01' and fecha < '2026-01-01'"
tasks:
  calibrate:
    score_on: test
```

```yaml
# templates/fraud.trees.cutoff-035.yaml
extends: fraud.trees.yaml
model_name: fraud.trees.cutoff-035
profile: local
postprocessors:
  - name: threshold
    parameters:
      cutoff: 0.35
tasks:
  postprocess:
    score_on: test
```

```bash
ml run sales14.trees.recal-dec --task calibrate --source train-017 --json
ml run fraud.trees.cutoff-035 --task postprocess --source fraud-017 --json
```

1. **Check the source.** The template’s problem, features, label definition and `pipeline` block must equal the source run’s. A stage run cannot change the estimator. Each run changes one declared stage. `calibrate` rejects a postprocessor list that differs from the source’s, and `postprocess` rejects a different calibration. It executes with the wheel and runtime lock retained in the source model archive, as a replayed evaluation does today.
2. **Plan only the stage windows.** The scoring boundary is the start of the split named by `score_on`. Reserve the correction window closest to that boundary, then the calibration window, with the [label horizon](#what-the-label-horizon-means) between them. Stage rows must end before the scored rows. Compare stage row keys with the fit keys recorded by the source run and reject any overlap, because a calibration fitted on rows the estimator trained on is biased. Reject a `calibrate` run that would invalidate a learned postprocessor when no correction window is available.
3. **Score the recomposed predictor.** Use the normal evaluation path on the requested split. Also score the unchanged source predictor on the same rows and store those values in the run summary as `source_metrics`, so each run carries its own before and after.
4. **Publish.** Store the new artifact, the predictor record and the metrics in one transaction. The model bytes are referenced by digest. A stage run never writes `model.tar.gz`.

**A schedule produces candidates. Only a release changes what is served.** A recurring job can run `calibrate` every few days against the newest mature outcomes, each time with a fresh request ID. A person or an approved policy then compares the candidate with the released predictor and [approves a release](#production-releases). The inference path never fits against incoming observations.

### Calibration by dimension

**Start with one global calibrator.** Inspect predicted probabilities against observed frequencies by dimension on validation data. For example, among rows scored near 0.30, one department might sell 15% of the time and another 45%. If that pattern persists across folds, try separate calibrators by department. A difference in sales volume alone is insufficient evidence.

Fortify already fits separate calibrators for routed experts. The shared library can also use a single estimator with several calibrators. For the PC Factory example, include `gerencia` in `dataset.inference_context` for routing and in `dataset.context` for reporting.

```yaml
calibration:
  name: platt
  fit_on: calibration
  window_days: 28
  scope: by_dimension
  dimension: gerencia
  min_positives: 50
  min_negatives: 50
  fallback: global
```

1. Fit a global calibrator on independent, unsampled calibration rows. For each department with enough positives and negatives, fit a separate calibrator using its raw scores and labels. The counts above are illustrative project settings. If either class is absent from the global calibration data, report a calibration error.
2. At prediction time, apply exactly one calibrator per row. Use the department’s calibrator when available and the global one for a missing value, unseen department or undersized group. Record fallback counts. A missing required input column is a schema error.
3. Use a dimension available at prediction time with one group per row. A project can derive a named band upstream, such as a price range. Each stage receives only its declared prediction-time fields through `inference_context`. [Reporting segments](#segment-evaluation) may overlap or use outcome data, so declaring them never activates grouped calibration.
4. Compare global and grouped candidates on the same validation rows using reliability tables, Brier score or log loss, alongside the project objective. Check the overall result and each group. Select the policy before shared-test scoring and repeat fitting independently within each fold.
5. Save the global and group calibrators, routing field, group mapping, eligibility limits and fallback policy in the [calibration artifact](#calibration-and-postprocessing-artifacts). Include routing inputs in the predictor’s inference schema and verify prediction parity after reload. Changing a reporting dimension only needs a new report. Changing calibration requires a [`calibrate` run](#refreshing-calibration-or-a-decision-rule) that fits and versions the calibration state. It leaves the model archive untouched. A new routing dimension changes the predictor’s required inputs, so its release needs a fixture that supplies the field.

### Correcting PC Factory forecasts

**Which output is misaligned?** The answer determines which stage to fit.

| Observation | Stage to investigate | Evidence to compare |
|---|---|---|
| Of the rows assigned a 30% sale probability, only 20% sell | Probability calibration after classification and before routing | Reliability by group, log loss and Brier score |
| The funnel forecasts 120 units for a group and 100 are observed | Quantity correction after the three-model funnel | Signed unit error, unit MAE and aggregate totals |
| Totals align before allocation but daily branch allocations drift | Project budget allocation and its inputs | Before/after totals at the same aggregation level |

PC Factory’s `ForecastFunnel.predict` applies routing, reverses the optional log transform and clips negative values. `predict_with_budget` then allocates the forecast. First reconcile product, branch, date, horizon and label availability. Check for missing rows, duplicated joins, returns and stock-outs. These are hypotheses to test. The review did not establish the cause or size of a live bias.

For a unit mismatch, compare the unadjusted baseline with this optional project postprocessor. The example learns a factor from historical forecasts with complete observations. The period and minimum support are illustrative.

```yaml
# Fragment replacing the complete ordered list of postprocessors
postprocessors:
  - name: forecast
    parameters:
      bundle: sales14_frozen_v2
  - name: unit_bias
    fit_on: correction
    window_days: 56
    parameters:
      group_by: gerencia
      min_rows: 100
      fallback: global
```

- **Fit once on historical predictions.** Freeze the classifier and probability calibrator first. Generate out-of-sample forecasts for a later correction window inside the training pool. Match exactly one observed quantity to each prediction. The correction target is `next14d_cantidad`, distinct from the binary label. For positive forecast totals, a candidate factor is `sum(observed) / sum(forecast)`. A ratio of 100/120 scales a future 12-unit forecast to 10 units.
- **Apply after prediction.** At inference the stage receives forecast units and group values. Use a frozen global factor for sparse, unseen or zero-total groups and identity if the global denominator is zero. Preserve raw units alongside corrected units. A multiplicative factor cannot recover missed sales from a zero forecast. Inspect those routing errors separately.
- **Check whether it generalizes.** Evaluate both paths on later validation dates and report `mean(predicted − observed)`, MAE and group-level totals. A better aggregate total can hide worse per-row error. Compare the policies before the shared test. Preserve all fitted state and record the correction window, support and bundle version.
- **Handle changing bias.** Once actuals mature, monitor error by forecast date and group. A scheduled [`postprocess` run](#refreshing-calibration-or-a-decision-rule) can fit a new version on recent, fully observed forecasts from the same frozen model and calibration and validate it on a subsequent period. A recalibration changes those forecasts, so `calibrate` refits this correction in the same run. Existing predictions keep their original correction version. The inference path never fits against incoming observations.

Use chronological windows for this example. Enforce the label horizon between fit, calibration, correction and validation. Fail planning if the requested history cannot fit the fold. For model calibration and forecast evaluation, see [scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html) and [Forecasting Principles and Practice](https://otexts.com/fpp3/tscv.html).

## Using Python directly

Use [project YAML and the JSON CLI](python.md#run-a-managed-experiment) for agent experiments. Project authors supply reusable Python implementations. Agents choose them by name, validate the effective plan, launch a managed task and inspect or replay it by run ID.

For a notebook, pass instances and keyed batches directly. The [visits example](python.md#fit-the-same-catboost-model-directly) defines the data, column groups, sampler and stopping period. A minimal fit on numeric binary batches looks like this.

```python
import machine_learning_lib as ml
from machine_learning_lib.evaluation.metrics import brier_score
from machine_learning_lib.pipeline.estimators.sklearn import LogisticRegression

pipeline = ml.Pipeline(
    problem=ml.BinaryClassification(positive_class=1),
    estimator=LogisticRegression(),
)
fit = ml.Trainer(seed=42).fit(pipeline, train_data=train_data)
report = ml.PipelineEvaluator([brier_score]).evaluate(fit.pipeline, validation)
print(report.metrics, report.predictions.fields)
```

Add output stages by wrapping the pipeline, as in `ml.Predictor(pipeline, calibrator=Platt(), postprocessors=[Threshold(cutoff=0.30)])`. `Trainer.fit` accepts either object and returns the fitted composition as `fit.predictor` next to `fit.pipeline`. `fit.predictor.with_postprocessors([Threshold(cutoff=0.50)])` returns a new predictor that shares the fitted pipeline and calibration. `Pipeline` rejects `calibrator=` and `postprocessors=` with an error that names `Predictor`.

The direct caller owns partition selection and outcome maturity. The predictor checks disjoint fit keys, learns transforms before sampling and fits optional calibration and correction on separate predictions. `Trainer.fit` returns a fitted copy for both direct options and a resolved policy. Use `fit_in_place` to fit the supplied pipeline explicitly. A managed task owns a fresh pipeline and its resolved fit policy. Both routes use the same stage lifecycle and scoring implementation. Only managed runs reserve an ID and publish results automatically.

## Registering a project and its components

**Decorate the implementation, import it in its category, then use the short name in YAML.** The project root declares `components.package: pcfactory_ml` once. The root `pcfactory_ml/__init__.py` can stay empty. Each category owns its public imports. Keep dependencies and packaging in `pyproject.toml`.

### Add a custom metric

**1. Define the function.** The decorator attaches a name, expected input and optimization direction. The function remains callable directly from Python.

```python
# src/pcfactory_ml/metrics/units.py
import numpy as np
from machine_learning_lib import register

@register.metric("units_mae", input="value", direction="min")
def units_mae(actual, predicted):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(predicted))))
```

**2. Export the function.** Add one import in the category's `__init__.py`. Import the decorated object explicitly so that other functions in the same file stay private.

```python
# src/pcfactory_ml/metrics/__init__.py
from .units import units_mae
```

**3. Select it.** A regression template can request `units_mae` for both evaluation and optimization. The [complete fragment](#optimizing-a-custom-metric) below shows both fields. Run `ml components --project projects/sales14` to see which names the project exposes.

### How a name becomes a class

For `pipeline.estimator.name: sales_net`, the library looks in the project's estimator category. The [network class](#neural-networks) declares `@register.estimator("sales_net")`. The category exports it with one import.

```python
# src/pcfactory_ml/estimators/__init__.py
from .sales_net import SalesNet
```

1. Bind the project handle to its own registry and the built-in catalog. When a custom estimator is requested, import `pcfactory_ml.estimators` and collect the decorated objects it exports. The library never walks the source tree.
2. Validate the estimator base class, public name and parameters. Resolve `sales_net` to `SalesNet` and create a fresh instance for each fit. Report duplicate names with both source paths. An unexported component is unavailable even if its file exists.
3. Use `ml validate` with `--show-resolved` on the template that selects the network to see the implementation. Record the kind, name, Python path and package identity for replay. A second project can independently define its own `sales_net`.

An import loads **the whole category**. Put optional dependencies inside the methods that need them and keep package initialization lightweight. A new architecture needs a decorated class and one import. Tuning an existing architecture needs only YAML. See the [registry contract](components.md#project-registry) for category names and failure cases.

### Project code in separate modules

```text
retail/
  pyproject.toml
  src/pcfactory_ml/
    __init__.py
    warehouse.py
    sources/          __init__.py, daily_sales.py
    estimators/       __init__.py, sales_net.py
    postprocessors/   __init__.py, forecast.py, unit_bias.py
    evaluators/       __init__.py, forecast.py
    metrics/          __init__.py, units.py
  projects/sales14/mlproject.yaml
  projects/sales14/templates/sales14.trees.yaml
```

```python
# src/pcfactory_ml/sources/daily_sales.py
from machine_learning_lib import DatasetSource, register
from pcfactory_ml.warehouse import read_snapshot

@register.source("daily_sales")
class DailySales(DatasetSource):
    def read(self, spec):
        return read_snapshot(version=spec.parameters["version"])
```

```python
# src/pcfactory_ml/sources/__init__.py
from .daily_sales import DailySales
```

```python
# src/pcfactory_ml/evaluators/forecast.py
from machine_learning_lib import Evaluator, Report, register
from pcfactory_ml.metrics import units_mae

@register.evaluator("forecast_metrics")
class ForecastMetrics(Evaluator):
    produces = {"units_mae": "min"}
    requires = {"value", "context.next14d_cantidad"}

    def evaluate(self, batch, predictions):
        actual = batch.context["next14d_cantidad"]
        error = units_mae(actual, predictions.value)
        return Report(scalars={"units_mae": error})
```

```python
# src/pcfactory_ml/evaluators/__init__.py
from .forecast import ForecastMetrics
```

The two forecast stages use `@register.postprocessor("forecast")` and `@register.postprocessor("unit_bias")` on their respective classes.

```python
# src/pcfactory_ml/postprocessors/__init__.py
from .forecast import ForecastFunnelStep
from .unit_bias import UnitBias
```

The evaluator calls the metric function directly. Select the evaluator for a binary pipeline that also produces forecast units. Select the standalone function for a quantity regressor. Configuring both would produce the same score twice. Before scoring, the framework checks exact key alignment and equal lengths. The project’s `ForecastFunnelStep` produces the unit values used in both evaluation and serving. The evaluator only measures them.

### Optimizing a custom metric

For a quantity regressor, the registered function receives aligned numeric arrays of actual units and predicted values. Use its registered name in both places.

```yaml
# Fragment for a regression template
problem: regression
evaluation:
  metrics:
    - name: units_mae
      input: value
trainer:
  strategy:
    optimize: units_mae
```

The registry supplies `min`. The library uses `units_mae` and its direction for scoring, fold aggregation, trial selection and ranking. A validation holdout produces `validation/units_mae`. For a binary classifier, the example at the top uses `forecast_metrics` to score the units emitted by the forecast postprocessor. A class can emit several named scores plus segment tables. Select the **output key** in `trainer.strategy.optimize`. Require exactly one producer for each key, including tie-breakers. Reject missing outputs, contradictory directions and incompatible prediction types during validation. A nonfinite objective makes a completed fit unrankable.

The estimator’s loss drives fitting. Early stopping monitors a supported inner metric. The comparison objective can be a business outcome computed after fitting. This lets agents optimize forecast error while training a classifier with log loss.

| Extension point | Minimum interface | Example |
|---|---|---|
| `DatasetSource`, `Splitter` | `read(spec)`, `split(rows, spec)` | Read a warehouse extract, enforce a time gap |
| `Sampler` | `sample(batch, seed)` | Balance the estimator training set |
| `Preprocessor` | `fit(X, y)`, `transform(X)` | Per-column imputation, project category encoder |
| `Estimator` | `fit` and declared prediction methods | Native sklearn adapter, boosting wrapper, PyTorch network |
| `Calibrator` | `fit(scores, y)`, `transform(scores)` | Platt, isotonic, temperature scaling |
| `Postprocessor` | `transform(predictions, context)`, plus `fit` for learned steps | Apply a threshold, compose forecasts or correct units |
| `Metric`, `Evaluator` | Scalar callable or `evaluate(batch, predictions)` | MAE, weighted recall, forecast impact by branch |
| `Trainer`, `Task` | `fit(...)`, `run(ctx) -> TaskResult` | Alternate training loop, multi-model evaluation |

Provide base classes for all these kinds, adapters for native sklearn estimators and transformers, and function wrappers for stateless steps, metrics and readers. A component declares its parameter schema, supported problems, required inputs, outputs and serialization method. Clone stateful components per fold. Persist fitted state for prediction. Reject a probability metric on a label-only estimator before fitting.

Prediction outputs have explicit meanings. Binary probabilities are a series for the declared positive class, selected using the estimator’s class order. Multiclass probabilities are an ordered matrix with a class map. Regression values carry their scale. Preserve raw scores, calibrated probabilities, labels and transformed values separately. Evaluation chooses an output by name.

## Neural networks

**Register a parameterized model like any other estimator.** Use the built-in tabular MLP as a first example of the shared adapter. Python owns the network topology. Agents tune the declared parameters in YAML. A general layer language is deferred.

```yaml
# templates/sales14.mlp.yaml
extends: sales14.baseline.yaml
model_name: sales14.mlp
profile: gpu
tasks:
  train:
    score_on: test
pipeline:
  estimator:
    name: tabular_mlp
    parameters:
      hidden:
        - 128
        - 64
      dropout: 0.15
      activation: relu
trainer:
  optimization:
    loss: bce_with_logits
    optimizer:
      name: adamw
      lr: 0.001
  max_epochs: 20
  loader:
    batch_size: 256
    shuffle: true
```

| Setting | Proposed location | Rationale |
|---|---|---|
| Architecture, output shape and logits | `pipeline.estimator` | Required to reconstruct the predictor |
| Loss, optimizer and learning rate | `trainer.optimization` | Tune fitting policy independently of topology. The neural adapter constructs them against the model’s parameters |
| Epoch limit, early stopping, checkpoint selection | `trainer` | Control the fit lifecycle |
| Batch size and shuffling | `trainer.loader` | Control how training rows are delivered. Membership and split hashes stay stable. Evaluation preserves key order and all rows |
| Instance and accelerator availability | `profile` | Resolve CPU/GPU resources independently of the architecture |

Lightning puts the loss computation in `LightningModule.training_step` and the optimizer setup in `configure_optimizers`. Its `Trainer` accepts `max_epochs`, and a `LightningDataModule` can build loaders with their batch sizes. Our YAML groups training options together. A Lightning adapter would pass them to the appropriate hooks. [LightningModule](https://lightning.ai/docs/pytorch/stable/core-api/lightning_module), [Trainer](https://lightning.ai/docs/pytorch/stable/core-api/trainer), [LightningDataModule](https://lightning.ai/docs/pytorch/stable/reference/data/datamodule)

The built-in `tabular_mlp`, `ft_transformer` and project networks use the same `TorchEstimator` adapter. Each network composes reusable layers in Python. The [estimator category](#how-a-name-becomes-a-class) exports the following class as `sales_net`.

```python
# src/pcfactory_ml/estimators/sales_net.py
from machine_learning_lib import register
from machine_learning_lib.pipeline.estimators.torch import TorchEstimator

@register.estimator("sales_net", dependency="torch")
class SalesNet(TorchEstimator):
    problem = "binary"
    output = "logits"

    def __init__(self, width: int = 64):
        super().__init__()
        self.width = width

    def build_network(self, schema):
        from torch import nn

        return nn.Sequential(
            nn.Linear(schema.numeric_width, self.width),
            nn.ReLU(),
            nn.Linear(self.width, 1),
        )
```

Select the custom network in the pipeline.

```yaml
pipeline:
  estimator:
    name: sales_net
    parameters:
      width: 96
```

The adapter calls `build_network` with the fitted feature schema. The adapter handles batching, seeding, best-checkpoint restoration and conversion of logits to probabilities exactly once. Save the weights, schema, class ordering, architecture parameters and factory version. Mixed data also needs fitted category vocabularies, unknown tokens, embedding sizes and tensor order.

The [component review](component-review.md) records how both projects' embedding, residual, MLP and transformer designs map to reusable layers. The original `simple_mlp.py` uses sigmoid output. An adapter for an existing probability network declares `output = "probability"` and uses binary cross entropy. A logits network leaves the link function to the adapter. [Network tests](../tests/models/test_torch.py) exercise both paths.

## Segment evaluation

**Define dimensions once under `evaluation.segments`.** Each scoring task computes a report on the same population as its overall score. PC Factory can group by branch or department using the column list in the baseline. Fortify can use a map of dimensions, named segments and conditions, matching its existing `_evaluation.yaml` format.

```yaml
# reports/amount-and-payer.yaml
evaluation:
  segments:
    Amount:
      "Up to 100": "transaction_amount <= 100"
      "Over 100 through 500": "transaction_amount > 100 and transaction_amount <= 500"
      "Above 500": "transaction_amount > 500"
    Payer:
      "Own line": "is_self_payment == 1"
      "Third party": "is_self_payment == 0"
      "High-value third party": "is_self_payment == 0 and transaction_amount > 500"
```

Include referenced fields in features, keys or evaluation context. Validate expressions and required columns against the snapshot. Support comparisons, membership and boolean combinations. A row can match several labels. Report coverage, missing values and overlaps. Only mutually exclusive, exhaustive groups have shares that sum to 100%.

### When reports are calculated

- **Train and evaluate.** Compute overall predictions once, then score each segment plus an all-rows reference. Use the same evaluator, weights and units. For Fortify, apply the model’s global threshold across segments and report recall, action share, missed value and sample counts. An optional segment-specific threshold is a labeled diagnostic. For PC Factory, slice the final forecast errors after the funnel runs.
- **Cross-validation.** For each fold model, compute segment metrics on the shared test rows. Report mean, sample standard deviation and valid fold count for each segment. Record population size once. Four evaluations of the same 200 orders still represent 200 orders.
- **Tuning, feature selection and curves.** Compute test segment reports for the validation-selected or predefined point. Record its ID. Keep any per-trial validation diagnostics under the validation split.
- **Sparse groups.** Preserve counts and mark undefined values with a reason, such as no positives. Report partial fold coverage. Segment breakdowns are diagnostic by default. A segment can affect rank only through an objective or constraint declared before the competition.

### Reading or extending a report after training

```python
import machine_learning_lib as ml

previous = ml.get_run("fraud-017")
print(previous.table("segments", dimension="Amount"))

# Apply a new set of conditions to the saved predictor and original test snapshot.
review = ml.run(
    previous.template,
    task="evaluate",
    source_run_id=previous.run_id,
    segments_file="reports/amount-and-payer.yaml",
    log_to_leaderboard=False,
)
print(review.table("segments", dimension="Payer"))
```

Read an existing breakdown directly from DuckDB. For a new breakdown, `evaluate` uses the source run’s pinned recipe, predictor, dataset snapshot, evaluation filters and thresholds. Only the segment definitions change. Save a linked evaluation run with its own ID and report version. The original score and findings remain reproducible.

A task without a saved model can support new groupings when `tasks.<name>.outputs.predictions` was enabled. Retain per-model predictions, stable keys, split and point IDs, labels, weights and evaluator inputs needed for replay. Join additional context by key from the pinned snapshot. If required predictions or context are unavailable, identify the missing inputs and which task needs to be repeated. Aggregate scores alone cannot reconstruct new groups.

Store `segments` in DuckDB and export `segments.csv` or Parquet on S3. Include run ID, definition digest, split, point, fold or aggregate, dimension, label, metric, value, unit, counts, spread and status. Attach summary tables to W&B. For agent queries, use `ml table fraud-017 segments --dimension Amount --json` and compare only matching definitions, populations and scoring policies.

## Ranking and tracking

### How Fortify would declare its objective

Fortify’s reference project measures how much positive transaction value the model catches near a false-positive rate (FPR) of 1%, with average precision (`auc_pr`) as the tie-breaker. Its operating point uses the closest achievable weighted FPR and the highest recall at that FPR. Report the achieved rate so readers can see when it exceeds the target. A strict cap would be a different metric version.

```yaml
# Fragment for a Fortify binary template
trainer:
  name: standard
  seed: 42
  strategy:
    optimize: recall_at_1pct_fpr
    direction: max
    tie_break:
      - auc_pr
evaluation:
  weight_by: transaction_amount
  metrics:
    - name: recall_at_1pct_fpr
      input: probability
      policy: nearest
    - name: auc_pr
      input: probability
  segments:
    - source_app
```

Weight both the operating point and the reported metrics by amount. A count-based leaderboard has a different unit. Training weights are independent. Use the global operating point for segment reports and include group sizes and undefined metrics. If the business needs a fixed action threshold, learn it on an inner split, freeze it as a `threshold` step in the [postprocessing artifact](#calibration-and-postprocessing-artifacts), and evaluate its actual performance separately. The operating point that a metric selects on scored rows stays an evaluation result and is never served.

### Leaderboard rules

**All tasks can appear on one leaderboard.** A template names the leaderboard once. Each opted-in invocation contributes one row with a visible `task` column. The row links to the per-fold, trial, curve and segment details.

```yaml
leaderboard:
  name: sales14-dev
  enabled: true
```

Set `log_to_leaderboard` to `false` under `tasks.<name>` to skip a specific task. For one invocation, use `log_to_leaderboard=False` in Python or `--no-leaderboard` in the CLI. Explicit caller flags take precedence, followed by the task flag and then the template flag. Opting in requires a leaderboard name. A template with no leaderboard block skips publication. W&B tracking, DuckDB storage and task outputs follow their own settings.

```yaml
# leaderboards/sales14-dev.yaml
name: sales14-dev
version: 1
reference: sales14.baseline
score_on: test
select_on: validation
fold_aggregation: mean
vary:
  - model_name
  - pipeline.estimator
  - evaluation.segments
  - trainer.optimization
  - trainer.max_epochs
  - trainer.loader
budget:
  runs_per_agent: 5
  seconds_per_run: 1800
  backend: local
```

Freeze the reference recipe, training pool, allowed feature pool, scoring rows, labels, evaluation filters, weights, metric definitions, decision rules and downstream bundle. Record the baseline run ID. Every eligible task evaluates **the same frozen test rows**, even when its training folds differ. Verify a fingerprint of the actual scored keys, targets, weights and scoring context after filtering. A failed prediction or dropped row must surface as an incomplete score.

**A stage-only change competes like any other entry.** List `calibration` or `postprocessors` under `vary` to admit [`calibrate` and `postprocess` runs](#refreshing-calibration-or-a-decision-rule). Postprocessors stay frozen unless listed, because most leaderboards fix their decision rules and downstream bundle. An admitted entry scores the same frozen test rows and shares the comparison key. Its row shows the task, the source run and the model, calibration and postprocessing digests, so a reader sees at once that the model is unchanged. Admit it only when its stage rows end before the test rows with the label horizon applied.

**Recent data needs a new leaderboard version.** A calibration fitted on rows after the frozen test period cannot rank on that period. Create a version with a later `test_period` and use an `evaluate` run of the released predictor on those rows as its reference. The released predictor, a recalibration and a new cutoff then rank on the same recent rows.

This leaderboard permits changes to diagnostic segments, such as the extra `is_pan` report in the second parent. Hash those report settings separately. If a segment affects the objective or an eligibility constraint, freeze its definition and membership in the scoring fingerprint and reject changes to it.

### How each task gets its score

| Task | Selection using training and validation data | Leaderboard score on the shared test set |
|---|---|---|
| `train` | Fit the specified pipeline once | Score of that pipeline |
| `cross_validation` | Fit one pipeline per training fold | Arithmetic mean of the fold models’ test scores |
| `tune` (hyperparameter fine-tuning) | Choose the trial with the best mean validation score | Mean test score of that trial’s fold models |
| `feature_selection` | Choose the feature subset with the best mean validation score | Mean test score of the selected subset’s fold models |
| `validation_curves` | Choose the parameter value with the best mean validation score | Mean test score at that parameter value |
| `learning_curves`, `time_learning_curves` | Use the predefined training size or time window | Mean test score at that point |
| `calibrate`, `postprocess` | Fit only the named stage on its reserved rows for a frozen source model | Score of the recomposed predictor |
| `evaluate` | Load a frozen predictor | Score of that predictor on the same rows |
| `adversarial_validation` | Measure separability | Diagnostic row with its own metric and no model rank |

```text
for each candidate:
    fit fresh pipelines on the training folds
    compute candidate mean across the matching validation folds
winner = select by validation mean, direction and declared tie-breaks
freeze the selected configuration and its fold models
for each selected model:
    evaluate on the same frozen test rows
publish one row with mean(test scores), sample standard deviation and fold count
```

A single fit has one score and no standard deviation. For sweeps, retain the current best candidate’s fitted state temporarily or reproduce its fits from the recorded seeds and folds. Only `train` publishes a reusable model. Only `train`, `calibrate` and `postprocess` publish a predictor. Store the selected point, validation mean, individual test scores, fold identities and training sizes. Require all planned scores to be finite before ranking. Apply the same aggregation to tie-break metrics.

For example, trial 7 wins on validation. Its four models score 1.10, 1.14, 1.16 and 1.20 units MAE on the same test rows. Publish **1.15** as its score. Averaging predictions before computing MAE would evaluate an ensemble, which needs its own entry. The spread describes sensitivity to the training fold. All scores share the same test observations.

### Comparing tasks

The table below uses illustrative values. Each row competes on test MAE in units, lower is better.

| Rank | Agent | Template | Task | Selected point | Fits | Test MAE | Std. dev. |
|---|---|---|---|---|---:|---:|---:|
| 1 | Claude Code | trees | train | Fixed configuration | 1 | 1.14 | — |
| 2 | Codex | trees | tune | Trial 7 | 4 | 1.15 | 0.042 |
| 3 | Gemini | trees | validation_curves | Depth 6 | 4 | 1.16 | 0.031 |
| 4 | Claude Code | trees | feature_selection | 1 feature | 4 | 1.17 | 0.028 |
| 5 | Codex | trees | cross_validation | All folds | 4 | 1.18 | 0.037 |
| 6 | Human | baseline | train | Fixed configuration | 1 | 1.22 | — |

Group by leaderboard version, frozen test fingerprint, fixed recipe fields, metric version, unit, direction and scoring policy. Keep task, selected point, training size, fold plan and aggregation as visible provenance and filters. The default standings span compatible tasks. Filter by task and fold plan for a controlled comparison of training methods. A sweep result describes the selected fold models. Refit with `train` and measure that artifact before promotion.

Rank completed, verified, in-budget entries at full precision using the reference objective and tie-breaks. Exact ties share a rank. Show failed, incomplete or incompatible entries with reasons. Agent standings use each agent’s best eligible entry and report attempt count and cost.

**Repeated use of the test set.** Agents see these test scores as they iterate, so this set becomes a development benchmark. For an independent release estimate, evaluate the frozen finalist on a separate unseen period outside this leaderboard.

### One W&B run per task invocation

Use **Weights & Biases (W&B)** as the first tracking provider. Preserve Fortify’s naming convention. W&B project = `project_name`, group = `model_name`, job type = task, display name = `{model_name}-{task}`. The run ID identifies a particular attempt. Store dataset and leaderboard tags, actor, agent model/version, hypothesis, parent run, seed, git revision, resolved config, component package versions, backend, time and resource use. Record cost when available.

Keep trial and fold details in the [task outputs](#what-each-task-saves). Use `job_type` as the visible task column. Store the resolved logging flag separately from W&B tracking status so an opted-out run stays outside the leaderboard after sync.

Store split-specific scalars such as `test/units_mae`, plus `headline/metric`, `headline/value`, `headline/direction`, `headline/best_point`, `headline/aggregation`, `headline/fits`, `headline/std` and `headline/comparability_key`. Mirror those fields in the DuckDB run summary or S3 `summary.json`. Deduplicate local and W&B records by run ID. `ml leaderboard sales14-dev --source local --json` reads the last verified local standings and reports sync freshness.

## Agent skills

**Use W&B as the live leaderboard.** Filter the Runs table by project, enabled membership, leaderboard version, comparison key and eligibility. Display all tasks by default and offer a task filter. Show the decision score, baseline delta, tie-break, agent, template, duration, cost, status and finding link. Sort the primary score in its declared direction. The library’s CLI applies all tie-breaks and computes per-agent standings. A static HTML export is optional and outside the first release. [W&B Runs table](https://docs.coreweave.com/products/wandb/runs/customize-run-display)

### Recording findings as well as numbers

Give each attempt an experiment record that a new agent can use to pick up the work. Save the initial hypothesis and proposed change before dispatch. The library writes measured results. An agent adds an attributed interpretation and links it to the run. Keep the full report as a versioned W&B artifact, with a short summary and artifact reference visible from the reporting run. [W&B artifact versions](https://docs.coreweave.com/products/wandb/artifacts/create-a-new-artifact-version)

```yaml
# Illustration of an agent report, attached to one run
run_id: trees-017
finding_id: trees-017-review-1
agent:
  client: claude-code
  model: example-model
  worker: worker-3
leaderboard: sales14-dev
baseline_run_id: baseline-001
hypothesis: Trees may capture interactions between price and recent sales.
change: Replaced logistic regression with CatBoost.
evidence:
  metric: test/units_mae
  baseline: 1.22
  candidate: 1.14
  delta: -0.08
  tables:
    - segments
conclusion: Overall error fell, but the gain may be concentrated in large branches.
next_experiment: Compare errors by branch volume on the same split.
```

The library persists each local report in `findings` and publishes it to W&B using the same finding ID. It fills the evidence fields from recorded metrics. Validate every referenced run and table. Keep failure details, configuration diff, exact replay command and links to artifacts. Corrections carry a new finding ID and a `supersedes` reference. A failed run still has a record. A missing interpretation is visible as `report_pending` and can be completed later.

### Concurrent agents

1. Issue a unique run ID per attempt, even when several workers use the same Gemini model or template. Record client, model version, worker, leaderboard and parent run separately. Charge the budget to the registered competitor identity across its workers.
2. Reserve each attempt atomically with a request ID. For distributed AWS competitions use a conditional write to a shared budget store. For local-only competitions reserve the attempt in the project’s DuckDB database under the same access lock used by imports. Replays of a request return its existing reservation. Failed fits count. Reconnect by run ID.
3. Give each run one writer. Agents submit reports through the library with unique finding IDs. Deduplicate retries. A later review of a finished run uses a separate linked report artifact and a reporting run excluded from rankings. Preserve the original evidence. W&B warns that concurrent processes sharing a run ID can produce unexpected results. [W&B run resumption](https://docs.coreweave.com/products/wandb/runs/resuming)
4. For a locked competition, persist the measured score, config digest, artifact checksums and accepted findings as create-only records in storage controlled by the project. Agents have read and submission access. Verify the W&B summary against that record before ranking. Treat mismatches as disputed. This integrity rule belongs to the library.
5. Recompute standings from eligible attempts on each query. Each agent writes only its candidate and report. No shared HTML, Markdown ledger or champion file needs concurrent edits.

### Skills shared by Claude Code and Codex

Ship one workflow with discovery files for Claude Code (`.claude/skills/`) and Codex (`.agents/skills/`). Other clients such as Gemini can use the same JSON CLI. The project supplies its guide, approved datasets, resource profiles and business rules.

| Skill | Action | Output |
|---|---|---|
| `ml-orient` | Read the project, leaderboard, eligible leader, prior findings, failures and remaining budget | Hypothesis and reference run |
| `ml-experiment` | Validate the allowed diff, reserve an attempt and run or resume the selected task | Run ID, terminal status or job handle |
| `ml-compare` | Inspect eligibility, deltas, segments and uncertainty | Ranked evidence and exclusion reasons |
| `ml-report` | Publish a finding, including failure details and a proposed next experiment | Attributed artifact linked to a run |

```bash
ml findings sales14-dev --include-failures --json
ml compare trees-017 baseline-001 --segments --json
ml report trees-017 --stdin --json  # Receive the finding from the agent
```

An agent starting a new session reads those findings before selecting a candidate. It can distinguish measured results from a previous agent’s hypothesis and see which changes have already been tried.

### How agents retrieve results

Start with `ml-results` for a question about previous experiments. Use the project database first. Return compact JSON through the CLI so Claude Code, Codex and other clients follow the same lookup order.

| Order | Skill | Action and stopping rule |
|---|---|---|
| 1 | `ml-results` | Check the project, schema version, last sync and pending imports. Search by experiment ID, template, task, label or exact run ID. Show IDs and status first |
| 2 | `ml-sync` | For a missing cloud run, stale results or a request for the latest standings, discover matching cloud IDs and import the requested scope. Report unresolved sources. Skip this step for complete, local-only queries |
| 3 | `ml-results` | Pin explicit IDs. For “latest successful” order by completion time then run ID. For “best” use the named leaderboard and its eligibility rules. List candidates when the request is ambiguous |
| 4 | `ml-compare` | Inspect summary, split, metric direction, comparison key and baseline before calculating a delta. Explain mismatches. Query only the relevant folds, trials, features or segments |
| 5 | `ml-findings` | Read the latest findings, superseded conclusions and failures for those IDs. Cite the run IDs, metric values, affected split, sync time and remaining uncertainty. Keep observations separate from hypotheses |

For example, an agent might need to answer “How stable was the last four-fold evaluation of `sales14.trees`?”

```bash
ml db status --json
ml runs --template sales14.trees --task cross_validation --status completed --limit 5 --json
# If the requested cloud result is missing, sync it and repeat the lookup.
ml sync --profile cpu-small --run-id cv-017 --json
ml inspect cv-017 --json
ml table cv-017 folds --limit 4 --json
ml findings --run-id cv-017 --json
```

Check that all four folds are present. Report the mean shared-test score, standard deviation and worst fold in the declared direction. Show the validation mean separately. Cite a prior finding only if it belongs to the relevant run or a comparable baseline. Fetch binary model data only for a request that needs it.

For custom questions, `ml db schema --json` lists the available tables and columns. Use bounded, parameterized read-only queries through the library. The following examples locate a completed attempt, then inspect the exact ID returned by the first query.

```sql
SELECT run_id, completed_at, backend
FROM runs
WHERE template = $template AND task = $task AND status = 'completed'
ORDER BY completed_at DESC, run_id DESC
LIMIT 5;
```

```sql
SELECT fold, train_rows, validation_rows, test_scores['units_mae'] AS test_mae,
       validation_scores['units_mae'] AS validation_mae
FROM folds
WHERE run_id = $run_id
ORDER BY fold
LIMIT 100;
```

Bind `template = sales14.trees` and `task = cross_validation`, then bind `run_id = cv-017` if that is the intended attempt. Both score columns use `MAP(VARCHAR, DOUBLE)`. A missing score is unknown. Never replace it with zero. Use `ml report` for findings so publication and local storage share a finding ID.

## Running on AWS

The submission and job handle examples below describe the target API. The [Milestone 4 guide](cloud.md) distinguishes the working offline paths from the provider integrations in progress.

Build the shared library into a versioned base image. Install the consumer wheel in the project training image and retain the original wheel file for inclusion in every saved model. The [AWS implementation plan](implementation.md#how-consumer-code-reaches-sagemaker) shows the build inputs and deployment checks.

Keep three small interfaces independent. `Backend` submits, checks, cancels and retrieves a task. `ArtifactStore` reads and writes versioned inputs and outputs. `Tracker` opens runs, records metrics, finishes runs and queries results. Start with local execution and DuckDB, AWS SageMaker Training and S3, and W&B. Project profiles supply region, execution role, S3 prefixes, ECR image digest, CPU/GPU instance, timeout and concurrency limits.

```python
import machine_learning_lib as ml

job = ml.submit(
    "sales14.trees", task="cross_validation", profile="cpu-small",
    log_to_leaderboard=False,
)
print(job.run_id, job.provider_job_id)
result = ml.run_handle(job.run_id, profile="cpu-small").wait(timeout=1200)
if result.status == "Completed":
    row, = ml.sync(profile="cpu-small", run_id=result.run_id)
    if row["status"] in {"imported", "refreshed"}:
        print(ml.get_run(result.run_id).table("folds"))
```

This asynchronous call stages a local Parquet snapshot in S3 for the same cross-validation task shown above. It returns a job handle. The completed task provides the fold table. This example opts out of the local leaderboard. For a competitive cloud task, enable a leaderboard whose resource policy permits SageMaker.

1. Resolve configuration locally. Validate S3 access, component package versions, tracking availability, image compatibility and the requested budget. Log secret references only. The job obtains credentials at runtime.
2. Reserve the run ID and budget, then stage the immutable request and manifest under `projects/<project>/runs/<run_id>/` in S3. Submit a SageMaker training job using a pinned ECR image with the library and project wheel installed. Persist the job ID immediately.
3. The container resolves the same category exports from the installed project wheel, verifies them against the submitted plan and invokes the same `execute(request)` as local Python. It owns the W&B run. Stream available metrics and upload the selected task’s [required and optional files](#what-each-task-saves) to the run’s S3 prefix.
4. Publish the completion manifest after verifying outputs. Reconcile remote failures and cancellations even if the container exits before logging. A tracking outage leaves a recoverable pending record. Retry publication by run ID without repeating the fit. Only confirmed W&B runs enter the competition.

Resolve the execution profile from YAML and any explicit overrides. Require a compatible budget for a competitive run. Untracked local exploration is available outside competitions. A future cloud provider can implement the backend and storage interfaces. A second tracking service can implement the tracker against the same summary schema.

## Project adoption

Start compatibility work for each consumer when that project begins [migration](implementation.md#consumer-migrations). The shared library uses synthetic fixtures until then.

| Project | Reuse and adapt | Evidence of compatibility |
|---|---|---|
| Fortify | Translate `@parent.yaml`, column groups, estimator aliases, sampling, training strategy and evaluation settings. Preserve preassigned holdouts, weighted metrics, segment reports and W&B summary names. | Replay a frozen CatBoost fixture. Compare row membership, transformed features, probabilities, weighted operating points, segment counts and reload behavior. |
| PC Factory | Translate `dataset.splits`, derived labels and saved splits. Map older multiclass and regression templates separately, including upstream model filters. Keep budget allocation and optimization in the project. | Swap one stage at a time in `ForecastFunnel`. Check binary vector, multiclass column order and `argmax + 1`, regression inverse transform, thresholds, nonnegative output and product/branch totals. |

PC Factory’s legacy loader expects `model.tar.gz` with a root `model.pkl`. Provide a compatibility exporter or a project store adapter and verify it with the current loader. Preserve old class import paths through a compatibility package when loading existing artifacts. The inspected binary candidate references a missing `base.yaml`. Recover that parent or reconstruct an explicit fixture before claiming historical parity.

### Source notes

The design draws on these local checkouts. Paths are relative to their respective repository roots.

- **Fortify** (`fortify-machine-learning`, `f537486`) — `fortify_machine_learning/{registry,run,trainer,tracking,summary,inspect}.py`, `tasks/{_runner,train,tune}.py`, `evaluation/{metrics/binary,segments}.py`, `backends/sagemaker.py`, the ClaroPay baseline and scoreboard, `.claude/skills/experiment/SKILL.md` and `docs/EXPERIMENT_NAMING_AND_LEADERBOARD.md`.
- **PC Factory** (`pcfactory-machine-learning`, `56528ae`) — `src/machine_learning/{config,dataset/core,model/pipeline,task/train}.py`, `projects/machine_learning_models/` configs and binary metrics, and `src/pcfactory/optimization/{data,funnel}.py`. Both ML trees include `model/estimators/pytorch/`.

## Build checklist

The [Milestone 1 release checks](checkpoint.md#milestone-1-release-checks) cover local execution. The [Milestone 2 checks](checkpoint.md#milestone-2-local-checks) cover local CPU models, held-out calibration and correction, and report replay. The [Milestone 2.5 checks](checkpoint.md#milestone-25-native-python-checks) cover the native Python API and parity with managed runs. The [Milestone 3 checks](checkpoint.md#milestone-3-local-workflows) cover search, local standings, result retrieval and offline provider verification. The [Milestone 4 checks](checkpoint.md#milestone-4-cpu-parity) cover CPU image builds, managed training and recovery. The [ownership map](checkpoint.md#remaining-ownership-and-acceptance-criteria) tracks remaining work. Items spanning several milestones stay open until their end-to-end criteria pass.

- [x] **Package and API.** Publishable Python package, typed configuration, marker discovery, template inheritance, task selection and resource overrides, project registries, decorators and explicit category imports, validation, shared CLI/Python entry point and optional dependencies for AWS, W&B, boosting and Torch.
- [ ] **Data.** Existing snapshots, read-only DuckDB, manifest hashing, split policies, filters, samplers, row weights and leakage tests. Check expression parity between readers, including nulls, nested logic and column comparisons. Verify preprocessing sees the full training fold and sampling affects only estimator rows. Prove local and S3 mirrors produce the same partitions.
- [x] **Calibration.** Test global and dimension-based fits, fold isolation, positive and negative counts, fallback for sparse or unseen groups, and routing after reload.
- [x] **Local models.** Column pipelines, sklearn adapters, CatBoost, LightGBM, XGBoost, calibration, postprocessing and named prediction outputs. Verify prediction parity in a clean environment using pinned packages. Check missing category exports and confirm that each configured project archive contains the exact training wheel and no loose source tree.
- [x] **Forecast correction.** Compare identity, global and grouped corrections on later validation dates. Load a two-asset synthetic predictor in both modes and reproduce corrected outputs without labels.
- [ ] **Separate stage artifacts.** Save the pipeline, calibration and postprocessors as three archives composed by one predictor. Run a recalibration-only and a threshold-only change as managed runs, rank them, release each and roll back without writing a model archive. Load and convert bundled archives. Follow the [Milestone 5 checklist](implementation.md#milestone-5--separate-calibration-and-postprocessing-artifacts).
- [x] **Local serving.** Exercise both loading modes, reuse environments across models, isolate different wheel builds and close workers cleanly. Verify approved manifests, prediction parity and rollback with two pinned runtime descriptors in the local rehearsal.
- [ ] **Deployed serving.** Verify the same release gates against real image digests and the deployment service during cloud integration.
- [x] **Native Python composition.** Train independent model instances, score with metric objects and segments, and reload verified files. Compare with the managed JSON CLI on the [same rows](python.md).
- [x] **Training and evaluation.** Shared trainer and task results, train/evaluate, binary, multiclass and regression metrics, weighted operating points, segment reports and project evaluators. Test named conditions, overlaps, global thresholds, sparse slices and post-training segment replay.
- [x] **Selection across folds.** Verify an independent business metric can select the winner. Test segment aggregation across folds, including undefined values and the shared population size.
- [x] **Experiment tasks.** Cross-validation, Optuna tuning, learning and validation curves, feature selection, time-based analysis and drift diagnostics. Test fold isolation and summary aggregation. Verify omitted and explicit `train` calls resolve identically, a child missing `profile` fails, and a one-call override leaves subsequent calls unchanged.
- [ ] **Task outputs.** Test model reload and metadata, optional diagnostics on supported and unsupported estimators, and CSV/Parquet round trips. Verify a four-fold run publishes one table and zero models in DuckDB and S3.
- [x] **Local results.** Implement versioned DuckDB tables, migrations, model chunk storage, scoped sync and explicit exports. Test two runs of one template, duplicate imports, a late finding, failed checksums, concurrent readers and writers, and offline model reload after staging cleanup.
- [ ] **Leaderboard.** W&B writer and reader, local summaries, comparison keys, versioned objectives, budgets, agent attribution, deterministic ranking, failed-run recovery, versioned findings and audit history. Verify reservations, retries and score integrity across workers. Test one leaderboard across tasks, opt-out precedence, best-point means for both directions, incomplete folds and consistent rankings in DuckDB and W&B.
- [ ] **Skills.** Install the experiment and results workflows for both clients. Verify agents can find and compare exact IDs using the documented query order. Have each submit a candidate to one fixture leaderboard. Verify concurrent writes, a failed attempt, a tie and an incompatible run.
- [x] **AWS CPU workflow.** Verify versioned S3 storage, a pinned CPU image, SageMaker job lifecycle, logs, runtime limits, reconnect and recovery. Compare the same small seeded task locally and remotely within declared tolerances.
- [ ] **GPU execution.** Build and run the versioned CUDA image on compatible hardware and verify reload and prediction parity.
- [x] **Neural networks on CPU.** Tabular MLP, project estimator classes, checkpoints, unavailable device handling and inference parity after reload. Test logits, class ordering and unseen categories.
- [ ] **Adoption.** Legacy config translators, artifact compatibility, small redistributable fixtures, project integration guides and parity tests for both projects.

### Decisions for review

1. **Competition protocol.** Select configurations on validation, rank all eligible tasks on the same frozen test set and reserve a separate period for independent release evaluation.
2. **PC Factory objective.** Start with unit MAE before budget allocation. If underforecasting and overforecasting have different costs, the project can replace it with a cost function and version the leaderboard.
3. **Network declarations.** Start with architecture presets and Python factories. Adopt a richer layer schema only when projects need to edit network topology directly in YAML.
4. **Stage bindings.** Bind a calibration to its model digest and a list of fixed postprocessors to the output contract, so a recalibration keeps the current cutoff. The stricter alternative binds every postprocessing artifact to the exact calibration and reissues the cutoff on each refresh.
5. **Stage code.** Stage artifacts carry no code. New calibrator or postprocessor code therefore needs a new wheel and a `train` run. Add a repackaging step, which pairs existing fitted state with a new wheel and proves prediction parity, only when a project needs it.
6. **Bundled archives.** Load them unchanged and convert on request with `split`, which gives the model a new digest once. The alternative reads the model out of a bundled archive in place and lets one digest mean two things.
7. **Template keys.** Move `calibration` and `postprocessors` beside `pipeline` and accept the nested keys throughout schema version 1. Keeping them nested would avoid churn in existing templates and leave the recipe at odds with what is saved.

The first end-to-end demonstration should let Claude Code and Codex submit comparable candidates, reproduce the winner from its resolved configuration, and explain how the winning score changes a project decision.

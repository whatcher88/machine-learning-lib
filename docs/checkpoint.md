# Architecture checkpoint

The [quickstart](../README.md#try-the-local-fixture) and [model guide](models.md) describe local training, evaluation, persistence and reload. The [design](design.md) describes the larger product. The [implementation plan](implementation.md) includes the native Python checkpoint between models and experiments. The [experiment guide](experiments.md) covers local search, leaderboards and agent workflows. Consumer adoption has its own schedule.

## Shared decisions

- **Composition.** Every `Pipeline` owns a column transformer, one estimator, an optional calibrator and ordered postprocessors. With no groups, the column transformer passes features through and still checks the input schema. Every fit gets fresh instances and independent parameter values.
- **Problem.** The pipeline’s problem definition specifies acceptable targets, class semantics and required outputs. Estimators declare capabilities. The trainer and persistence code share the same pipeline interface across model families.
- **Availability.** A dataset declares features, evaluation context, prediction-time context and outcomes. A label expression can compare an outcome with a known predictor. When outcomes are unspecified, every column in the label expression is treated as an outcome. A postprocessor receives only its declared prediction-time fields. A learned correction can name a separate observed outcome for fitting.
- **Fit order.** Reserve disjoint stopping, calibration and correction rows. Fit transforms on the remaining training fold. Apply trainer filters and sampling to estimator rows only. Transform stopping rows using frozen state. Fit calibration on held-out scores, then correction on a separate batch. Validation and test never fit a stage.
- **Output.** `predict(X, context=...)` returns keyed `Predictions` with named fields and an optional ordered class matrix. `predict_all` is a compatibility alias. Raw outputs survive downstream transformations. Report class order, positive class, units, scale and calibration status in `output_schema`.
- **Discovery.** Export each decorated adapter from its framework or project category. The registry collects exports and checks collisions before constructing components. The project handle builds and reloads with that same registry. Adding an estimator within a family requires no edit to a central class list. Native dependencies load inside adapter methods.
- **State.** A fitted stage owns a private reader and writer. The pipeline records the recipe, class identities, serializer versions, schemas and ordered state paths. The loader checks the archive codec and schema, resolves only prediction categories, checks component identities and restores fitted state. Project joblib codecs require a verified archive. The project store or approved release supplies the external digest. Runtime checks the locked environment and installs the retained wheel for isolated execution.
- **Execution plan.** Resolve once, capture effective parameters, component identities, input digests, partition assignments and scoring evidence. A trusted plan can reconstruct a request without rereading YAML. The scoring fingerprint includes ordered keys, targets, weights and required evaluation context. Training fold changes have a separate membership fingerprint.

## Evidence required before parallel work

Run `python -W error -m pytest -q` with the [test dependencies](../tests/README.md). Run the entire suite again from a wheel outside the source tree. Failures in the rows below block a handoff that depends on that contract.

| Check | Evidence in this checkout | What the check establishes |
|---|---|---|
| A · Mixed features | [Feature pipeline](../tests/fit/test_feature_pipeline.py) | Two column groups, ordered imputation and scaling, missing strings, pandas categories, unseen levels, passthrough, column order, type rejection, source mapping and exact transformed feature replay |
| B · Isolation | [Fitted stages](../tests/fit/test_fitted_stages.py), [dataset](../tests/data/test_dataset.py), [expressions](../tests/data/test_expressions.py) | Fold-only vocabulary, sampling after preprocessing, retained source IDs, stopping rows, independent score calibration and correction, context restrictions, NaN and exact decimal comparisons |
| C · Problems | [Binary](../tests/fit/test_pipeline.py), [regression](../tests/fit/test_problem_pipelines.py), [custom multiclass](../tests/integration/test_custom_pipeline.py) | Positive class first, strings, signed fractional values, weights, nonalphabetical class order, preserved output fields and reload |
| D · Extension | [Registry](../tests/project/test_registry.py), [custom wheel](../tests/integration/test_custom_pipeline.py) | Add a project scikit-learn estimator and preprocessor by export, isolate nested parameters, reload without evaluators, fit and score with built-ins alone |
| E · Persistence | [Plan identities](../tests/project/test_config.py), [combined archive](../tests/integration/test_local_pipeline.py), [v1 model](../tests/fixtures/binary-v1.json) | Equivalent plans, independent scoring and membership evidence, retained legacy model, schema and codec disagreement, component and archive round trips |

The low-level integration fixtures use synthetic runtime pins. The release checks below use installed packages and the actual environment lock. The original multiclass fixture uses a project-defined random forest.

## Milestone 1 release checks

On December 14, 2026 the editable checkout and the installed wheel each passed all **241 tests** on macOS with Python 3.11.8, package index access disabled and warnings treated as errors. The installed `ml` command also passed the [quickstart](../README.md#try-the-local-fixture). All 65 Python modules in the wheel matched the tested source files byte for byte.

Run the [offline suite](../tests/README.md#architecture-checkpoint) from an editable checkout and from its installed wheel with the tests copied outside the checkout. Use Python 3.11 and treat warnings as errors. Each test copies the January 2026 fixture before writing anything.

| Area | Evidence | Observed result |
|---|---|---|
| Project and execution | [Public API and CLI](../tests/api/test_local_run.py), [recipe options](../tests/project/test_local_options.py) | Python and CLI resolve identical plans with the same options. Validation and discovery create no run. Training executes after reservation in a worker with the exact consumer wheel. Repeating the request returns its run ID. A conflicting body fails. |
| Data and splits | [Readers](../tests/data/test_sources.py), [split policies](../tests/data/test_splits.py) | Frames, Parquet snapshots, read-only DuckDB relations and project readers use the same row rules. Tests exercise deterministic processing, time, preassigned, random, grouped and stratified validation, label maturity and frozen keys. |
| Fit and scoring | [Sampler and adapter tests](../tests/fit/test_followup.py), [tasks](../tests/score/test_train.py) | Tests check oversampling lineage, fitted scaling, native importance, unavailable diagnostics, weights and access to test rows. Fixed predictions give a hand-calculated units MAE of 0.75. The fitted baseline scores about 0.46752 on the same four keys. The metric is recomputed from the saved predictions. |
| Standalone evaluation | [Mixed regression and scoring-only input](../tests/api/test_local_run.py) | The built-in regression pipeline imputes, scales and encodes missing and unseen categories. Evaluation uses only test rows without fit weights or training filters. The weighted MAE, scoring fingerprint and keyed predictions match training. Evaluation publishes a report without another model. |
| Storage | [Transactions](../tests/store/test_store.py), [recovery](../tests/store/test_recovery.py) | The versioned result stores metrics, named output tables, diagnostics and verified archive chunks. Tests cover metadata-only reads, competing reservations, failed writes, retry, staged imports, late findings, migrations and explicit exports. |
| Runtime | [Private environments](../tests/runtime/test_runtime.py), [trusted loads](../tests/api/test_local_run.py) | The two loading modes reproduce predictions exactly without the project source or input. Built-in models need no consumer wheel. Tests cover same-version wheel changes, concurrent preparation, worker cleanup, mismatched locks and changed bytes. |
| Release | [Promotion and rollback](../tests/releases/test_rehearsal.py) | With no project database, two approved model and runtime pairs serve in succession. Restoring the first reproduces its output. Bad digests, an incorrect runtime and wrong reference predictions leave the active release unchanged. |

The runtime requires POSIX locks, a matching interpreter with `venv` and `ensurepip`, and installed or retained dependency files matching the lock. The S3 test supplies bytes through a local reader. Release tests use digest-pinned local runtime descriptors and actual isolated Python workers. They contact no cloud service or container registry. The [installed-wheel workflow](../.github/workflows/offline-local.yml) runs the same tests in CI.

## Milestone 2 local checks

Three parallel sessions started from Milestone 1 at `42d7d5c`. Integration owns the shared contracts, configuration, runtime, CLI and public tests. Reproduce the checks with the [optional CPU model instructions](../tests/README.md#optional-cpu-models).

On December 14, 2026, the code at `65788e6` passed **429 tests** with no skips on macOS and Python 3.11.8. The suite ran outside the checkout from a wheel with CatBoost 1.2.10, LightGBM 4.7.0, XGBoost 3.2.0 and Torch 2.15.0. All 136 Python modules in the wheel and installed package matched the source files byte for byte. The core editable environment passed **363 tests** and skipped the 66 optional model cases. Both runs disabled package index access and treated warnings as errors.

The [shared component review](component-review.md) traces the changes to the two earlier projects and records differences for migration. The installed CLI resolved a regression recipe with a project trainer and the `random_forest` shorthand to `random_forest_regressor`. The Python API trained it with numeric, boolean and string columns, constant fills, rare-level grouping and ordinal encoding. After moving the sample project source away, isolated prediction reproduced all 12 saved rows exactly.

A separate archive check trained 15 pipelines with the previous library wheel at `017985f`. It covered all three problems for random forest, CatBoost, LightGBM, XGBoost and the tabular MLP. The new wheel loaded each verified archive and reproduced the saved predictions exactly. This check exercises the library codecs with a synthetic runtime lock. The installed-worker tests exercise real locks.

At `c2a51ba`, the installed CLI reproduced the [visit segment example](../README.md#add-a-report-to-a-saved-run). The two groups contained three rows and one row. Both the training result and the linked report recorded an overall MAE of approximately 0.46752 units.

| Area | Evidence | Acceptance case |
|---|---|---|
| Packages and model selection | [Layout](../tests/contracts/test_package_layout.py), [selection](../tests/project/test_estimator_selection.py), [previous names](../tests/models/test_previous_paths.py) | All 28 library initializers contain only documentation and exports. Discovery works without optional frameworks. Each family resolves to one concrete class for its problem. Ambiguous families and incompatible roles fail before fitting. |
| Preprocessing and training | [Shared transforms](../tests/fit/test_shared_transforms.py), [trainer selection](../tests/score/test_train.py) | Fit categorical vocabularies on training rows, handle missing and unseen values separately and construct a project trainer only for fitting. |
| Estimators | [Common CPU contract](../tests/models/test_parity.py) | Random forest, CatBoost, LightGBM and XGBoost handle all three problems, fitted vocabularies, weights, class order, target metadata, diagnostics and reload. |
| Neural networks | [Reusable layers](../tests/models/test_torch_modules.py), [Torch tests](../tests/models/test_torch.py), [project network](../tests/models/network_ml/estimators/sales_net.py) | The MLP and FT-Transformer support mixed features. A project network can return logits or probabilities. Tests cover a single row, ordered inputs, stopping, checkpoint selection and fresh-process prediction. |
| Metrics | [Weighted metrics](../tests/evaluation/test_metrics.py), [operating point](../tests/evaluation/test_operating_point.py), [segments](../tests/evaluation/test_segments.py) | Fixed predictions give independently calculated scores. The nearest weighted 1% FPR policy retains tied scores, reports the achieved rate and uses one threshold across slices. Sparse slices keep their counts and reasons. |
| Fitted output stages | [Calibration](../tests/calibration/test_platt.py), [unit bias](../tests/calibration/test_unit_bias.py), [composite](../tests/calibration/test_composite.py) | Routing, maturity, fallback, ordered frozen assets, state binding, preserved raw outputs and exact replay without observed outcomes. |
| Public entry points | [Python and CLI](../tests/api/test_model_reports.py) | The worker uses only required extras. Saved project code works after removing its source. Changing a report preserves the score, original report and threshold. A changed snapshot is rejected. |

On the synthetic forecast fixture, the mean signed error was −1 unit per row before correction. Global correction brought it to zero, while MAE stayed at 3 units. Grouped correction reduced MAE to zero on each of three later validation dates. This checks the calculation and routing on controlled data. Each consumer will need prospective evidence before adopting a correction policy.

Local verification covers CPU execution. GPU devices, cloud jobs, live tracking and consumer migrations remain separate.

## Milestone 2.5 native Python checks

The [agent workflow and developer examples](python.md) share a synthetic visits recipe. The [consumer comparison](component-review.md#direct-python-composition-and-managed-experiments) records why the two entry points share the same fitting and scoring code.

### Initial verification at `835ceda`

On December 14, 2026, the code at `835ceda` was tested on macOS arm64, Python 3.11.8, from a regular wheel installed in two separate environments. The wheel SHA-256 was `8e6bcaf9ac3b87d7b3c87de91c364209fd4244d53762c9d536ea8fcc9e9dbc20`. All 141 Python modules and the type marker matched the source, wheel and both installations byte for byte. The package layout check covers 28 documentation-and-export-only initializers.

Run `PIP_NO_INDEX=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -W error -m pytest -q tests` on separate copies of the tests outside the checkout. See the [wheel instructions](../tests/README.md#architecture-checkpoint) and [native cases](../tests/README.md#native-python-and-cli-parity).

| Environment | Milestone 2 baseline | Milestone 2.5 |
|---|---|---|
| Core test lock | 363 passed, 66 optional skips | **369 passed, 72 optional skips** |
| Core with CatBoost 1.2.10, LightGBM 4.7.0, XGBoost 3.2.0 and Torch 2.15.0 on CPU | 429 passed | **441 passed, no skips** |

- **Managed experiment.** The [CLI parity test](../tests/api/test_native_parity.py) checks discovery, resolved validation, training, inspection, fitted schemas, raw and calibrated probabilities, labels, history, segments, metrics, keyed replay and a changed template. The same suite checks logistic regression without optional libraries. The [quickstart](../README.md#try-the-local-fixture) and its pinned replay produced MAE 0.46751955 on four test rows.
- **Model comparison.** Following the [walkthrough](python.md#run-a-managed-experiment) with the installed CLI produced validation binary log loss 0.461475 for CatBoost and 0.467758 after changing the YAML estimator to LightGBM. Replaying the first run ID reproduced all three original scores after the edit. The comparison uses synthetic data and leaves test rows untouched.
- **Notebooks.** Both notebooks passed format validation and ran from start to finish in fresh Jupyter kernels using the optional wheel. The [CatBoost fit](../examples/train_catboost.ipynb) learned preprocessing on 1,800 rows, sampled 963 estimator rows, selected iteration 76 and reproduced all 400 keyed validation predictions exactly after standalone reload. ROC AUC was 0.724583 and Brier score was 0.146997. The [manual loop](../examples/compare_models.ipynb) reproduced that fit, reported forest log loss 0.466168 and verified that the second fit left the first predictor unchanged.
- **Boundaries.** The [direct API tests](../tests/api/test_native.py) cover unregistered local components, independent fits, aligned weights, positive-class order, held-out correction, multiclass and regression replay, optional checkpoints and runtime dependencies. Standalone files support built-in prediction stages with an independently trusted digest. Custom inference stages require the managed wheel path for portable reload.
- **Lint.** Ruff 0.17.7 passed on all changed Python files and notebooks. `ruff check --isolated --select E4,E7,E9,F src tests examples` passed. The broader default rules reported 13 findings in 11 untouched files verified byte-identical to `22c54f3`.

### Review checks at `f6bec97`

The new wheel has SHA-256 `c02a88677c4c2d9ffe3c2b405e60771761263ee0770516ac57aad70ee0553011`. All 141 modules and the type marker matched the checkout and both installations. The [native tests](../tests/api/test_native.py) exercise cutoff edits before fitting, after fitting and after loading a saved model. Both trainer constructors leave their input recipe unfitted with `fit` and return the supplied model with `fit_in_place`. The [task tests](../tests/score/test_train.py) cover project trainers returning a fitted copy or a diagnostics mapping.

All three notebooks executed in separate Jupyter kernels on the installed wheel. The [CLI workflow](../.github/workflows/offline-local.yml) also checks their Python cells in the boosting job.

| Example | Observed behavior |
|---|---|
| [CatBoost](../examples/train_catboost.ipynb) and [cutoff edit](python.md#save-and-reload-a-standalone-file) | Changing the cutoff from 0.30 to 0.50 changed 45 of 400 labels. Saving and reloading at 0.50 changed zero labels. The probabilities stayed identical. |
| [Named candidates](../examples/compare_models.ipynb) | CatBoost at depths four and six and a forest at depth five produced three independent reports. Their validation log losses were 0.461475, 0.463744 and 0.466168 respectively. |
| [Python component and YAML](../examples/project_component.ipynb) | Two managed runs used the same project postprocessor and different basket sizes. Only expected units changed. Replaying the first run reproduced its scores on all 20 validation sessions. |

### One pipeline for all three problems

The installed Python 3.11 wheel has SHA-256 `0562a07af4f9bfa4ac2790f4e57b18e950236b70aa8f0e2c003e19b8a63943d4`. All 142 Python modules and the type marker matched both the core and optional installations. The focused core checks passed 110 tests and skipped five optional model cases.

- The [three-problem notebook](../examples/pipeline_problems.ipynb) ran in a core-only kernel. A shared feature recipe and classifier produced a named positive-class probability and an ordered three-class matrix. The regressor returned expected items for the same held-out sessions.
- The [native tests](../tests/api/test_native.py) check that the trainer fits the pipeline's one calibrator on all held-out keys after undersampling. They also check the legacy constructors, duplicate arguments and conflicting positive labels. The [task tests](../tests/score/test_train.py) cover both project trainer signatures.
- A separate format check used three models saved by the wheel at `b2b0614`. After verifying each archive digest, the new pipeline codec reproduced every prediction exactly for a binary model with positive class `0`, a three-class forest with a nonalphabetical class order and a linear regressor with units. The public standalone loader correctly rejected the changed installation. Production reload still requires the runtime pinned by the archive.

## Milestone 3 first integration

Base `b994f7b` is the Milestone 2.5 merge on `codex/m2-integration`. Its installed-wheel, boosting and Torch CI jobs passed. The [experiment guide](experiments.md) describes the local task and the shared score.

On December 14, 2026, all 146 Python modules and the type marker matched both installations and the wheel with SHA-256 `5cf2519396be9316047979b00b8b1046c419d1a999d5a38bea7dbec666a8df68`. Tests ran offline outside the checkout on Python 3.11.8 with warnings treated as errors. The full installation passed 470 tests. Core passed 397 and skipped 73 optional cases. A subsequent 38-test contract, task and fold check passed in each environment, including 14 additional cases. Across both passes, the full installation passed **484 distinct tests** and core passed **411**. Ruff passed on all changed Python files.

- [Fold tests](../tests/data/test_folds.py) exercise all four splitters, composite keys, outcome availability, overlap rejection and the order of inner holdouts.
- [Task tests](../tests/project/test_cross_validation.py) exercise independent fits, validation before test access, missing tie-breaks, duplicate folds, regression, weighted multiclass scoring, class order and sparse segments.
- [The example CLI test](../tests/api/test_local_run.py) recomputes both test scores from keyed predictions. The [CatBoost test](../tests/api/test_native_parity.py) covers mixed data, sampling, fold diagnostics, two inner holdouts and segment counts.
- [Summary tests](../tests/contracts/test_experiment_summaries.py) check the fixture against the same aggregation used by CV. The ranking tests check its expected standings.

## Milestone 3 local workflows

The integration on top of `bf1ec06` connects the experiment tasks, ranking and tracking workstreams. The [search recipe](../tests/fixtures/example/templates/example.search.yaml) and [leaderboard](../tests/fixtures/example/leaderboards/units.yaml) are executable from the [quickstart](../README.md#compare-experiments-on-a-leaderboard).

- **Selection.** The [installed API checks](../tests/api/test_experiments.py) exercise the real task dispatcher. Three validation candidates yield six fold rows with exactly two test scores. Training scores about 0.46752 MAE and the selected curve point scores 0.47913. The diagnostic returns drift evidence with no headline.
- **Ranking and tracking.** The [configured adapter test](../tests/tracking/test_wandb.py) uses the W&B SDK interface with a local double. It compares the stored headline fields and selected point across training, CV and a search with a second seed. It checks the diagnostic exclusion and disputes a modified score. No live account or credentials are used.
- **Recovery.** The [store tests](../tests/store/test_recovery.py) read a version 1 database and migrate it on the first write. A fit retry creates a distinct attempt. Repeating a publication or importing a verified run preserves its ID. Local sync transfers completed runs and findings. A missing failed parent still counts toward an imported retry’s budget.
- **Agents.** Both client directories link to seven [shared skills](../skills/). The [CLI workflow](experiments.md#agent-workflows) uses YAML, bounded result queries, selected folds, pinned comparisons and attributed findings.

### Installed verification on December 15, 2026

The wheel has SHA-256 `bd207e73437920fd8c09a79587410c48c4eb0457d82a2f7a8552a66a54c772ce`. All 171 modules and `py.typed` matched the checkout and both installations. Each suite ran outside the checkout with Python 3.11.8, package indexes disabled and warnings treated as errors. Both environments passed `uv pip check`.

| Installation | Tests passed | Optional skips |
|---|---:|---:|
| Core | 553 | 88 |
| Core with CatBoost, LightGBM, XGBoost, Torch on CPU and Optuna | 641 | 0 |

Two simultaneous CLI processes submitted identical recipes under different agent IDs. Both ranked first on the three rows remaining after the evaluation filter. The test verified that the provider received no row keys. The [documented comparison](experiments.md#compare-the-search-with-training) reused both CLI run IDs in Python and reproduced the MAE difference of +0.01161275. Syncing twice to a second store refreshed both results without duplicates.

All four [example notebooks](../examples/) ran as Python cells against the full installation. Ruff passed on the changed Python files and the repository-wide E4, E7, E9 and F checks. The skill validator accepted all seven definitions. Both directories resolve to the same seven files.

## Milestone 4 offline integration

The [cloud rehearsal](cloud.md) starts from `6fc63b9`. On December 15, 2026, the installed wheel with SHA-256 `1491bd8539f4363555df4624cb3b25ecc793ca90b54e50245c6b33105e3ebbaa` matched all 179 Python modules and `py.typed` in the checkout and both test environments. Both passed `uv pip check`. Tests ran on Python 3.11.8 outside the checkout with indexes disabled and warnings treated as errors.

| Installed environment | Command against a copy of the tests | Result |
|---|---|---|
| Core | `python -I -B -W error -m pytest -v --tb=short tests` | 572 passed, 88 optional skips |
| Core with boosting, Torch on CPU and Optuna | `python -I -B -W error -m pytest -v --tb=short contracts cloud store tracking` from the copied test directory | 92 passed |

Both runs include all 19 [cloud tests](../tests/cloud/). Ruff passed on the changed files and on the repository-wide E4, E7, E9 and F checks.

- **Preview.** The [documented command](cloud.md#try-an-offline-preview) resolved `example.baseline` with seed 42 and two forward folds. The CLI created no results database. The Python and CLI previews agree. Both reject stale image identities through the same validator.
- **Training and CV.** The [worker test](../tests/cloud/test_worker.py) used the [example snapshot](../tests/fixtures/example/data/rows.parquet) from the base commit and a retained consumer wheel. With the original project moved away, keyed predictions and fold tables matched the local results and metrics agreed within 1e-12 absolute and relative tolerance. The imported training archive reloaded in isolation. Preserving the Parquet range index resolved an initial mismatch in the fold table checksum.
- **Recovery.** [Transfer tests](../tests/cloud/test_objects.py) verified that interrupted publication stays hidden, bad outputs stay pending and a malformed completion does not block verified results. A second import refreshed metadata without retrieving model bytes. A retry retained its failed parent and attempt number in a fresh store and a store with prior history.

These checks used an in-memory object store and a synthetic image receipt on one machine. The [three adapters](cloud.md#parallel-assignments) subsequently landed together in PR #16.

## Milestone 4 public workflow

On December 15, 2026, the wheel built from the integration work on top of `dcec6bc` had SHA-256 `de9a13242be4c46d811bd845db5abb1499e382374b0e131b28a078610b6c2f6a`. All 203 Python modules, `py.typed` and the three Dockerfiles matched the checkout and both installations byte for byte. Both environments passed `uv pip check`. Tests used Python 3.11.8 outside the checkout with package indexes disabled and warnings treated as errors.

The core suite ran in two disjoint groups using the same installed wheel. Together they covered all test modules. **714 passed and 89 skipped**, including the optional SDK check. Ruff passed for the changed files and the repository-wide E4, E7, E9 and F checks.

With the [AWS dependency overlay](../requirements/py311-aws.lock), `python -I -B -W error -m pytest -v --tb=short tests/cloud tests/contracts tests/tracking tests/store` passed 235 tests, including 162 cloud checks. The [SDK test](../tests/cloud/sagemaker/test_sdk.py) checks boto3 request shapes with stubbed responses. A read-only SageMaker status check returned `ValidationException` with `Requested resource not found.` for an absent training job. The submission regression test distinguishes that response from other validation errors.

The [public workflow test](../tests/cloud/s3/test_workflow.py) used injected service clients and an isolated interpreter. It covered a lost create response, cancellation, retry lineage, read-only previews, training, restart after a tracking failure, sync from a fresh project and isolated model reload. The [parity script](../examples/cloud_parity.py) reproduced local test units MAE `0.46751955031445863` and matched all four keyed predictions from the offline worker. A separate generated rehearsal project failed cloud validation as expected before a verified image receipt existed.

## Milestone 4 CPU parity

On December 15, 2026, the [merged implementation](https://github.com/whatcher88/machine-learning-lib/commit/8886d05ed91cbebed848cc085588bd424799749e) passed the [CPU rehearsal](cloud.md#prepare-a-live-parity-check). The fixture was `example.baseline` with seed 42, a synthetic Parquet snapshot and the example consumer wheel. The build used Linux amd64, Python 3.11.18 and the CPU training entry point.

| Check | Evidence |
|---|---|
| Docker | Local base and consumer builds succeeded. Restarting the launcher reused the completion with zero new writes. |
| Managed training | A single `ml.m5.large` in `us-east-1` completed on the first attempt. The limit was 300 seconds and SageMaker reported 53 billable seconds. |
| Parity | Local and managed test units MAE both measured `0.46751955031445863`. Both prediction fields matched on all four test keys. The largest absolute difference was `2.22e-16`, within the `1e-12` tolerance. |
| Recovery | The live result imported into a fresh DuckDB database. Reload in a Linux container on the same Mac with networking disabled and an empty cache preserved all 14 input keys. |
| Idempotence | Replaying the verified object copies into another empty database returned `imported` then `refreshed`. Both passes retained one run, two artifacts, one model chunk and four prediction rows. |
| Tracking and cleanup | The submitting host published five synthetic metrics to W&B and verified them through the SDK. Cleanup removed the temporary execution role, ECR repository, bucket and object versions. |

The separate [fresh-runner CI job](../.github/workflows/offline-local.yml) uses a synthetic versioned object store produced by the [container test](../tests/cloud/s3/test_workflow.py). The second runner rebuilds the wheel from its source distribution, compares the bytes, installs it and imports the run twice. It clears the object store before inspecting the local result and reloading the model. Only the generated fixture crosses runners. No live AWS objects, credentials, training database or runtime cache are transferred.

The live model archive SHA-256 was `e2d5c5fa075970764739f5bf1a93179b68b4d58a85f0df9f6aa9095aeeb26e93`. The tested ECR manifest digest was `sha256:3cd718cf5b20afe4c57bf18408af7fab09b4758d57de14c605301be97c98a167`. GPU execution, W&B credentials inside a training container and production serving are outside this CPU verification.

## Remaining ownership and acceptance criteria

Use the [design checklist](design.md#build-checklist) for cross-milestone gates. The [parallel development plan](implementation.md#parallel-work-after-the-first-local-run) separates image building, S3 and the SageMaker lifecycle once the request and completion manifests are agreed.

| Area | Remaining check |
|---|---|
| [Clients and tracking](design.md#agent-skills) | Exercise discovery and submission in the two actual clients. The CPU run verified W&B metric readback. Cross-client ranking and publication from inside SageMaker remain separate checks. |
| [Cloud extensions](design.md#running-on-aws) | Verify the CUDA recipe on a GPU host before claiming hardware parity. Production serving still needs its deployment and rollback checks. |
| [Adoption](design.md#project-adoption) | Start the fraud and retail project translators, original artifact compatibility and project-specific parity when each consumer begins migration. |

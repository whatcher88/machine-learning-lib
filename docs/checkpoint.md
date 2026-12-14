# Architecture checkpoint

**Milestone 1 is complete for local training, evaluation, persistence and reload.** The [quickstart](../README.md#try-the-local-fixture) uses the same project as the public acceptance tests. The [design](design.md) describes the larger product. The [implementation plan](implementation.md) separates future model, experiment and cloud work.

## Shared decisions

- **Composition.** Every `BasePipeline` owns a column transformer, one estimator, an optional calibrator and ordered postprocessors. With no groups, the column transformer passes features through and still checks the input schema. Every fit gets fresh instances and independent parameter values.
- **Problem.** The requested problem selects a thin subclass. It defines acceptable targets, class semantics and required outputs. Estimators declare capabilities. The trainer and persistence code share the same pipeline interface across model families.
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

The low-level integration fixtures use synthetic runtime pins. The release checks below use installed packages and the actual environment lock. Calibration and correction in these fixtures are synthetic. The multiclass proof uses a project-defined random forest.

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

## Remaining ownership and acceptance criteria

Use the [design checklist](design.md#build-checklist) for work that spans milestones. Start consumer compatibility checks when each project begins migration.

| Design area | Owner and timing | Remaining acceptance test |
|---|---|---|
| [Model families](components.md#adapters-and-neural-networks) | M2 Models | CatBoost with native categorical routing, LightGBM, XGBoost and broader sklearn adapters. Full multiclass and regression metrics, history, importance, class and target metadata, and numerical parity |
| [Calibration](design.md#calibration-by-dimension) and [correction](design.md#correcting-pc-factory-forecasts) | M2 Calibration | Production global and grouped mappings, sparse and unseen fallback, routed frozen assets and prospective correction tests with mature outcomes |
| [Segments](design.md#segment-evaluation) | M2 Evaluation | Named and overlapping conditions, sparse slices, weighted operating points, replay after training and versioned business objectives. M3 adds fold aggregation |
| [Neural networks](design.md#neural-networks) | M2 Models after estimator parity | Torch adapter, tabular MLP, package-defined networks, device and checkpoint restoration, unknown tokens, ordered tensors and logits converted once |
| [Experiment tasks](design.md#how-tasks-use-the-training-pool) | M3 Experiments | One leakage-tested fold executor before Optuna tuning, curves, feature selection, temporal analysis, adversarial validation and drift. Expose custom task options and outputs |
| [Ranking and tracking](design.md#ranking-and-tracking) | M3 Ranking and Tracking | Frozen scoring population and objective, budgets and reservations, selection and ties, retry recovery, opt-out precedence, W&B and DuckDB summary parity |
| [Agent workflows](design.md#agent-skills) | M3 Agent workflows | Install both clients' experiment and result skills, compare runs by ID, attach versioned findings, verify concurrent writes, attribution and audit history |
| [Cloud execution](design.md#running-on-aws) | M4 Cloud | S3 mirror and sync, CPU/GPU images, SageMaker logs, reconnect and cost limits. Prove local/remote parity in a separately authorized job |
| [Adoption](design.md#project-adoption) | Each consumer migration | Fortify and PC Factory translators, fixtures, original artifact compatibility and project-specific parity when that consumer begins migrating |

## Parallel restart

Use one tested Milestone 1 commit for all sessions. Integration owns changes to shared types, registry contracts and fixtures. Keep each assignment with its own tests.

| Session | First independent proof | Dependency for combining |
|---|---|---|
| Integration | Keep the public train, evaluate, reload and rollback tests green | Review new shared contracts and replay the retained codec fixtures |
| Models | Fit and reload a native categorical estimator on a mixed feature fixture | Agree on adapter round-trip tests before adding more model families or a neural network |
| Evaluation | Add multiclass and regression metrics and segment reports against fixed predictions | Reuse named fields and the explicit class axis, then compare real estimator outputs |
| Calibration and correction | Exercise sparse groups, unseen values and held-out corrections on frozen scores | Combine with the new models only after their output schemas and raw scores are stable |

The [parallel development plan](implementation.md#parallel-work-after-the-first-local-run) lists follow-on dependencies. Continue to run checks A–E and the public release checks at each integration point.

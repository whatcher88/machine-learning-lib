# Architecture checkpoint before the second parallel handoff

The first four assignments proved a binary example. The next handoff requires evidence that a different schema, problem, estimator and prediction policy can use the same pipeline. The [design](design.md) describes the intended product. This page records what runs today, who owns the remaining work and how to verify each handoff. [Milestone 1](implementation.md#milestone-1--configuration-local-train-and-reload) stays open until its public entry points pass the release checks.

## Shared decisions

- **Composition.** Every `BasePipeline` owns a column transformer, one estimator, an optional calibrator and ordered postprocessors. With no groups, the column transformer passes features through and still checks the input schema. Every fit gets fresh instances and independent parameter values.
- **Problem.** The requested problem selects a thin subclass. It defines acceptable targets, class semantics and required outputs. Estimators declare capabilities. The trainer and persistence code share the same pipeline interface across model families.
- **Availability.** A dataset declares features, evaluation context, prediction-time context and outcomes. A label expression can compare an outcome with a known predictor. When outcomes are unspecified, every column in the label expression is treated as an outcome. A postprocessor receives only its declared prediction-time fields. A learned correction can name a separate observed outcome for fitting.
- **Fit order.** Reserve disjoint stopping, calibration and correction rows. Fit transforms on the remaining training fold. Apply trainer filters and sampling to estimator rows only. Transform stopping rows using frozen state. Fit calibration on held-out scores, then correction on a separate batch. Validation and test never fit a stage.
- **Output.** `predict(X, context=...)` returns keyed `Predictions` with named fields and an optional ordered class matrix. `predict_all` is a compatibility alias. Raw outputs survive downstream transformations. Report class order, positive class, units, scale and calibration status in `output_schema`.
- **Discovery.** Export each decorated adapter from its framework or project category. The registry collects exports and checks collisions before constructing components. The project handle builds and reloads with that same registry. Adding an estimator within a family requires no edit to a central class list. Native dependencies load inside adapter methods.
- **State.** A fitted stage owns a private reader and writer. The pipeline records the recipe, class identities, serializer versions, schemas and ordered state paths. The loader checks the archive codec and schema, resolves only prediction categories, checks component identities and restores fitted state. Project joblib codecs require a verified archive. Runtime still owns the external trust record, environment and wheel installation.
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

The integration tests use synthetic runtime pins and locally trusted test digests. They exercise the library and a real consumer wheel in-process. They do not establish independent production trust, environment provisioning, storage durability or release rollback. The calibration and correction implementations in these tests are synthetic. The multiclass proof uses a project-defined random forest.

## Remaining ownership and acceptance criteria

These assignments extend the [session ownership table](implementation.md#ownership-and-handoffs). A named assignment owns its acceptance test even if the original contributor moves to another session. Use the [design checklist](design.md#build-checklist) to track end-to-end completion.

| Design area | Owner and timing | Remaining acceptance test |
|---|---|---|
| [Project and task selection](design.md#project-discovery-and-compute-profiles) | M1 Integration | Public Python and CLI agree on effective parameters, profile overrides, task options, validated outputs and application errors. Pin dependencies and run clean-install CI |
| [Sources and processing](design.md#dataset-and-training-policy) | M1 Data follow-up | Read existing frames, a read-only DuckDB relation, partitioned snapshots and project sources. Execute deterministic processors. Prove equivalent row selection across readers |
| [Splits and horizon](design.md#selecting-train-and-test-rows) | M1 Data follow-up | Preassigned validation, random, stratified and grouped splits, varying label maturity and replay of frozen keys. Protect test access during selection |
| [Fit policy](design.md#balancing-the-fit-rows) | M1 Fit follow-up with Data and Score | Plan fit windows from recipe policy, align evaluation filters and distinct scoring weights, trace oversampled or synthetic rows to sources and reject invalid weight combinations |
| [Feature transforms and adapters](components.md#pipeline-components) | M1 Fit follow-up | Exercise additional native transformers, generated feature importance, unsupported diagnostics and categorical passthrough with the shared adapter suite |
| [Training and evaluation](design.md#what-a-training-task-runs) | M1 Score | Implement the task, evaluator composition, weight support, estimators with and without diagnostics, and independent business objectives. Run standalone evaluation on a frozen archive |
| [Result contract](design.md#the-task-result-contract) | M1 Integration and Score | Version the final task result envelope and output table descriptors with Store. Validate requested history, importance and prediction exports. Preserve report-only runs without a model |
| [Local results](design.md#local-results-in-duckdb) | M1 Store | DuckDB migrations, request reservation and retry equality, transactional chunks, findings, metadata-only reads, concurrent access, trusted export and failure recovery |
| [Serving](design.md#serving-a-model-with-custom-components) | M1 Runtime with Bundle | Exact-wheel training, independent digests, locked dependencies, both loading modes, worker reuse and cleanup, version isolation, release checks and rollback. Keep old codec fixtures in CI |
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

Use one tested Git commit for all sessions. Integration owns shared interfaces and reviews contract changes centrally. Data and Fit follow-ups remain open under their owners.

| Session | First independent proof | Dependency for combining |
|---|---|---|
| Integration | Bind `Project`, the execution plan and task context to the public API and CLI | Score supplies the task, Store the transaction, Runtime the worker |
| Store | Persist the shared result and opaque archive, then retry and export without loading a model | Agree on result envelope and trusted digest record with Integration |
| Score | Reproduce fixed prediction metrics, then run the task on mixed-data and regression fixtures | Use the common `predict` response and declared scoring fields |
| Runtime | Provision a clean local worker with a retained wheel and verified model | Use the trusted digest record and execution plan for the combined test |

A session can develop against its fixtures independently. Integration reruns checks A–E and the combined tests at every merge. Close Milestone 1 only after the [public release checks](implementation.md#first-working-release) pass offline through both interfaces.

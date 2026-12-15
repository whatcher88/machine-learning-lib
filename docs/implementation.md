# Implementation plan

This plan turns [the behavior design](design.md) into a Python package. [Component contracts](components.md) define the boundary between the package and consumer code. The [architecture checkpoint](checkpoint.md) records local release evidence and remaining ownership.

| Milestone | Outcome |
|---|---|
| [1 · Local execution](#milestone-1--configuration-local-train-and-reload) | Resolve a project recipe, train, evaluate, save and reload a verified pipeline |
| [2 · Models](#milestone-2--model-families-and-output-correction) | Train several model families, calibrate probabilities, correct forecasts and replay segment reports |
| [2.5 · Native Python](#milestone-25--native-python-composition) | Compose and evaluate independent model instances and verify parity with managed YAML runs |
| [3 · Experiments](#milestone-3--search-shared-ranking-and-agents) | Share one fold executor, select by validation, rank comparable results and support agent workflows |
| [4 · Cloud](#milestone-4--aws-packaging-and-cloud-parity) | Package CPU and GPU images and prove parity between local execution and AWS |

[Consumer migrations](#consumer-migrations) start when each project adopts the library.

For new sessions, check [remaining ownership](checkpoint.md#remaining-ownership-and-acceptance-criteria) and use the [parallel development plan](#parallel-development-plan) for handoffs. The milestones describe what must work together. The [execution sequence](#execution-sequence) describes a single ML run. Independent sessions can build several of those steps at once.

## First working release

Keep the original binary example as a compatibility fixture. Also run the mixed-column, regression and project-defined multiclass checks before sharing a new baseline. The first working path resolves an inherited YAML template, reads a frozen Parquet fixture, fits a CPU model, computes a custom business metric, stores a model and results in DuckDB, and reloads the model from a new process. The same fixture exercises the CLI and Python API.

```bash
export ML_PROJECT="$(mktemp -d)/example"
cp -R tests/fixtures/example "$ML_PROJECT"
ml validate example.baseline --show-resolved --request-id demo
ml run example.baseline --request-id demo --json
ml inspect example-001 --json
```

Use the run ID returned by `ml run` in place of `example-001`. See the [quickstart](../README.md#try-the-local-fixture) for installation and the matching Python calls. The first fixture uses a built-in logistic regression baseline, a small custom prediction transform and a fixture-only evaluator. Use synthetic inputs to exercise both loading modes and a local release rehearsal. Start [consumer compatibility work](#consumer-migrations) when each project begins migrating.

### Package boundaries

| Module under `src/machine_learning_lib/` | Owns | Depends on |
|---|---|---|
| `types` and `contracts` | Typed batches, prediction fields, result records, public base classes and errors | Standard library and declared core data types |
| `config` and `registry` | Project discovery, inheritance, validation, category imports, normalized plans | Contracts and decorated project exports |
| `data` | Readers, expression compilation, keys, manifests, partition plans and fold checks | Contracts and validated data specifications |
| `pipeline` | Build, run and restore the ordered prediction stages and their fitted state | Contracts and resolved component factories |
| `training` | Fit policy, row selection, stage-specific training splits and diagnostics | Batches and the pipeline fit interface |
| `evaluation` and `tasks` | Scalars, segment reports, task orchestration, fold and sweep aggregation | Data and training through task context |
| `artifacts` and `results` | Model codecs, checksums, DuckDB schema, migrations, persistence and sync | Typed result records |
| `runtime` and `releases` | Environment checks, private environment cache, inference workers and release verification | Verified artifacts, runtime locks and prediction contracts |
| `backends` and `tracking` | Local execution, SageMaker submission, S3 and W&B adapters | Backend, artifact store and tracker interfaces |
| `api` and `cli` | Public functions, argument binding, errors and JSON rendering | The same application functions |

Export the small public API from the library root. Keep optional dependencies behind adapter methods and check availability when selected. Every `__init__.py` contains only a package docstring, imports and an optional list of public names. Put implementations in named files. The [package checks](../tests/contracts/test_package_layout.py) enforce this convention in both the library and its sample projects.

Use the [shared component review](component-review.md) when planning work from Fortify or PC Factory. Each assignment should identify related source modules in both projects, explain what can be shared, and include a test of the behavior being carried over. Record a reason and scope for any differences. Consumer installation and production parity have separate acceptance tests.

**Python 3.11** is the minimum version. The offline runtime uses POSIX file locks, a compatible interpreter, `venv` and `ensurepip`.

### Pipeline layout

Keep the [prediction stages](design.md#what-belongs-in-the-pipeline) together. The problem determines the target and output contracts. The framework determines which adapter constructs the native estimator.

```text
src/machine_learning_lib/pipeline/
  base.py                       # One Pipeline for Python, YAML and archive reload
  problems.py                   # Target rules, class order, positive class and units
  binary.py, multiclass.py, regression.py   # Earlier constructor names
  columns.py                    # Fit groups, validate schemas, preserve lineage
  preprocessors/                # Imputation, scaling, rare levels and encoding
  estimators/
    sklearn/
      base.py
      logistic_regression.py
      linear_regression.py
      random_forest_classifier.py
      random_forest_regressor.py
    catboost/                   # lightgbm/ and xgboost/ use the same layout
      base.py                   # Native fitting, datasets and serialization
      classifier.py             # Binary and multiclass objectives
      regressor.py              # Continuous targets
    torch/
      base.py                   # Schema, tensors, checkpoints and prediction
      _training.py              # Batches, losses, optimizer and stopping
      mlp.py                    # Registered tabular_mlp adapter
      ft_transformer.py         # Registered ft_transformer adapter
      modules/                  # Reusable layers
      networks/                 # Composed torch.nn.Module classes
  calibrators/platt.py
  postprocessors/unit_bias.py
  factory.py                    # Resolve the problem and stages for the same Pipeline
  state.py                      # Stage state, identities, schemas and legacy reload
```

The [registry](../src/machine_learning_lib/registry/catalog.py) collects decorated exports and enforces unique names. For a family shortcut, exactly one concrete adapter must support the selected problem. A resolved recipe records its concrete name and implementation path. The [path compatibility checks](../tests/models/test_previous_paths.py) cover the original booster and forest identities.

### Execution sequence

1. **Resolve.** Bind the project and load only the recipe fields eligible for inheritance. Resolve the requested task, profile, outputs and optional leaderboard. Check the component interfaces and validate the model problem, objective and requested fields.
2. **Plan.** Identify input snapshots and generate a versioned request containing normalized task options, data rules, seeds, code digests and target resources. Preview split bounds, output requirements and selection rules. A validation command creates no run, budget reservation or paid job.
3. **Reserve.** Allocate a run ID for one request ID. Reserve costs only for the applicable competition. Store the intended backend and submission state. A repeated submission with the same ID and body returns the existing handle. Reject different bodies under an existing ID.
4. **Execute.** Both backends call the same task implementation. Every fold receives fresh components. The context supplies test rows only after selection. The task returns a typed `TaskResult`.
5. **Persist.** Validate required fields, write a complete local transaction or publish an S3 manifest after its objects, then publish the tracking summary. Record publication failures for retry. Return the same `RunResult` shape through Python and CLI.
6. **Read.** Python’s `ml.get_run` and the CLI’s `ml inspect` retrieve metadata, `result.table` reads a named output, and `ml.load` loads the selected model. Compare runs using the scoring fingerprint. Loading, syncing and reporting never allocate a second training attempt.

## Parallel development plan

The following bootstrap and handoff plan records the completed Milestone 1 work. For new assignments, use [parallel work after the first local run](#parallel-work-after-the-first-local-run).

### Shared starting commit

The integration session goes first on `codex/m1-integration`. Include the design documents in the shared Git history so every worktree has them. Prepare one tested starting commit with the following pieces.

- A Python 3.11 package skeleton, dependency declarations, test runner and a check that importing the core needs no consumer or cloud SDK.
- The minimum [shared types](components.md#what-crosses-a-component-boundary) for the first fixture. Agree on the resolved request and data spec, keyed batches, prediction and report fields, `TaskContext`, `TaskResult` and `RunResult`. Define the model reader/writer, verified archive and result store interfaces. Include the lightweight registration decorators so fixture components are importable before registry discovery exists.
- One read-only synthetic project under `tests/fixtures/example/` with inherited YAML, a small Parquet snapshot, a custom transform and evaluator. Include expected partition keys, a fixed prediction batch with a hand-checked metric, and sample archive bytes for storage tests. Each session copies mutable inputs to its own temporary directory.

**Ready to split** when `python -m pytest tests/contracts` passes offline in a fresh checkout with the declared dependencies installed. The tests construct a request, import the fixture components, pass keyed fixture data through the public types and exercise the reader/writer and result interfaces with in-memory test doubles. A working trainer, database and worker are unnecessary at this point. Give every initial session the same commit SHA.

### First four sessions

These are the original bootstrap assignments. See [current ownership](checkpoint.md#remaining-ownership-and-acceptance-criteria) before moving contributors to the next assignments.

| Session | Start from the shared commit | Next assignment |
|---|---|---|
| 1 · Integration | **Project** — configuration and registry | **Integration** — wire the Python API, CLI and local backend as pieces land |
| 2 · Data | **Data** — reading and partitioning | **Store** — DuckDB persistence and reads |
| 3 · Models | **Fit** — pipeline and trainer | **Score** — evaluation and the training task |
| 4 · Packaging | **Bundle** — wheel and archive | **Runtime** — isolated workers, loading and release rehearsal |

These are suggested assignments. **Store** and **Score** can start immediately in additional sessions using the shared samples. **Runtime** can test worker lifecycle early, but needs **Bundle** to verify and load a real archive. With fewer sessions, take the next unclaimed assignment as soon as its inputs exist. A slow assignment holds up only the checks that consume it.

### Ownership and handoffs

Paths below are relative to `src/machine_learning_lib/`. Each owner also writes its matching tests under `tests/<assignment>/` using the lowercase assignment name. The proof column describes what another session can rely on before the full application exists.

| Assignment | Exclusive implementation paths | Proof for handoff |
|---|---|---|
| Project | `config/`, `registry/` | [Resolve](#project-and-component-resolution) the inherited fixture to the agreed request. Reject a missing profile and duplicate component aliases |
| Data | `data/` | Given the sample data spec, return the expected [partition keys and batches](#data-and-fitting). Shuffling rows preserves membership and no label crosses its cutoff |
| Fit | `pipeline/`, `training/` | Pass [checks A–E](checkpoint.md#evidence-required-before-parallel-work) with Data, Project and Bundle. Require mixed features, multiple problems, sampled and held-out stages, custom components and exact replay |
| Score | `evaluation/`, `tasks/train.py` | Reproduce the hand-checked metric from fixed predictions. Run [TrainTask](design.md#what-a-training-task-runs) with a test context and return a `TaskResult` without writing to storage |
| Bundle | `artifacts/` | Build the [whole consumer wheel](#building-and-restoring-a-consumer-wheel), write and verify an archive with sample fitted state, and reject changed bytes before importing project code |
| Store | `results/`, including all database migrations | [Persist](#persistence-and-read-api) a sample result and opaque archive bytes. Verify request retries, chunk integrity, export and metadata-only inspection without loading the model |
| Runtime | `runtime/`, `releases/` | Launch a fixture task with the bundled wheel. Exercise [environment reuse and worker cleanup](#loading-in-an-isolated-worker) and [release rollback](#verifying-a-production-release) with a fixture codec |
| Integration | `api/`, `cli/`, `backends/`, package root exports, `tests/integration/` | Bind the real implementations, supply the task context and run the [integration checks](#integration-checks) through public entry points |

The integration session owns `types/`, `contracts/`, registration decorators, shared fixtures and contract tests, packaging files, dependency locks, CI and shared documentation throughout. If a session needs a shared change, send a minimal failing example and the proposed signature to integration. Land the change once, update affected branches and rerun their contract tests. Continue unrelated work while it is pending.

### Running a session

Keep the integration branch in the lead session. Give each other active assignment a separate Git worktree and branch, for example `codex/m1-data`. Start follow-up assignments from the latest tested integration commit containing their prerequisites. Keep environments, test databases and writable caches separate.

The lead records each assignment, owner, branch, base SHA, status and handoff commit in one place in the integration thread. Mark work ready for review when its proof passes and integrated after the combined checks pass. A replacement session resumes the recorded branch and commit.

**Opening prompt for the lead**

> Lead Milestone 1 using the parallel development plan in `docs/implementation.md`. Prepare and test the shared starting commit first. Report its SHA, the contract test results and the assignments ready to start. Take Project and maintain the integration branch. Leave Data, Fit and Bundle to their owners.

**Example prompt for a feature session** — substitute the assignment, base commit and test path.

> Implement Data from `<base-sha>` in your own worktree. Read the ownership table in `docs/implementation.md`, the linked milestone requirements and `docs/components.md`. Change only your assigned paths and tests. Use the shared fixtures and contracts. Run `python -m pytest tests/contracts tests/data`. Return your branch, commit SHA, test commands and results, any assumptions or blockers, and the integration check now ready to run.

### Integration checks

The lead tests each ready branch against the latest integration commit before merging it. Check the diff for overlapping ownership and run contract and assignment tests again. As each combination below becomes available, connect it through the integration code and run its check with real implementations. If a check fails, isolate the failing change, return it to its owner and continue with independent branches.

| Required assignments | Integration check |
|---|---|
| Project + Data | Resolve the same fixture through Python and `ml validate`. Check the exact split keys and confirm validation creates no run |
| Data + Fit + Score | Run one in-memory training task on real batches. Use the returned pipeline to predict the same ordered test batch and independently recompute the metric |
| Fit + Bundle + Store | Save a fitted pipeline, export it from DuckDB, verify the archive against its trusted run record and compare the bytes with the original |
| Bundle + Runtime | Restore a verified sample archive without the checkout. Check same-version wheel isolation and failed release recovery |
| All assignments | Run the [first working release](#first-working-release) from a clean checkout. Check CLI/Python agreement, training with the bundled wheel, idempotent retries, both loading modes, prediction parity and rollback. Run the full offline suite |

### Parallel work after the first local run

Target `main` for each pull request. When several sessions need a shared change, open its PR first. Workers can start from the same tested commit in parallel. Once the shared change lands, update each branch against `origin/main`, inspect `git diff --stat origin/main...HEAD` and run the assignment checks before opening its PR. If the prerequisite was squash-merged, carry forward only the assignment’s commits.

The lead verifies the actual PR base and checks the combined changes on `main` after merging. If a dependency still needs review, record it in the handoff so the merge order is clear.

| Milestone | Can proceed together | Shared dependency or final check |
|---|---|---|
| 2 · Models | CatBoost adapter, multiclass and regression metrics, synthetic composite predictor | Establish the common estimator round-trip tests before adding the MLP. Freeze the composite predictor’s raw outputs before testing learned correction |
| 2.5 · Native Python | Object composition, single-fit results, independent scoring and notebooks | Preserve the managed agent workflow and demonstrate equal keyed predictions, metrics and reload on a shared recipe |
| 3 · Experiments | CV executor, ranking on fixed summaries, W&B adapter and local result queries | Land one fold executor before splitting tuning, curves and feature selection. Publish the summary schema before comparing rankings. Exercise agent workflows once the JSON CLI is stable |
| 4 · Cloud | Image build, S3 store and SageMaker lifecycle using local test doubles | Agree on request and completion manifests first. Combine the verified image, store, tracker and backend for one explicitly authorized parity job |

Model extensions can overlap CV and ranking once the local training and result interfaces pass. Cloud adapter tests can start against stable interfaces without running a paid job. For each new batch of assignments, repeat the ownership and handoff process. Keep [consumer migrations](#consumer-migrations) separate until each project adopts the library.

## Milestone 1 — Configuration, local train and reload

**Complete locally.** See the [verification record](checkpoint.md#milestone-1-release-checks) for the tested interfaces, fixtures and deployment boundaries. Live cloud parity is part of Milestone 4.

### Project and component resolution

- Locate the nearest `mlproject.yaml` or accept an explicit project path. Resolve path fields from that project root and parent references from their declaring files. Keep context local to the project handle. Include the project name in remote paths and database metadata.
- Parse YAML with duplicate-key rejection and typed schemas. Merge ancestors in declared order, visit each canonical path once, and detect cycles on the active stack. Preserve a field-to-source map. Validate the final model separately from partial parents. Reject missing child profiles and inherited task selection.
- Implement the [project registry](components.md#project-registry). Read `components.package` from the project marker. Attach declarations with `@register` decorators and collect the public classes and functions exported by each required category’s `__init__.py`. Resolve names by kind inside the project handle. Refuse duplicate aliases, incorrect base classes, incompatible callable signatures, unsupported weights, invalid parameters or conflicting metric directions.
- Normalize request fields before hashing. Record recipe, evaluation policy, data membership and full run identity separately. Exclude transient storage locations and credential values. A new estimator is a new run. Moving the same snapshot between disk and S3 preserves its comparison identity.
- Fail with the field path, originating YAML file, attempted value and valid alternatives. Cover an invalid parent, repeated ancestor, conflicting registration, missing optional dependency and two projects with identical template names.

**Registry acceptance tests**

- Import a decorated class before opening either of two projects. Give each project a different implementation of the same name. Alternate lookups and reopen the first project in the same process. Check that the correct classes resolve even with cached imports.
- Leave one decorated helper out of `__init__.py`, import its module separately and confirm it stays unavailable. Export the helper and verify discovery in a fresh process. Reject duplicate aliases, a name shared by a metric and evaluator, and an estimator exported as a sampler.
- Resolve a built-in with no consumer package configured. Run a custom CPU estimator alongside a network export without installing Torch. Selecting the network must identify the missing dependency before fitting. A broken import inside a category must surface as an import error.
- Check `ml components` against the fixture’s expected public names and assert that `ml validate --show-resolved` and the Python API select identical implementations. Loading a saved pipeline must leave the training-only evaluator module unimported.

### Data and fitting

Build one typed boolean expression tree for filters, period assignments and labels. Validate column references against a source schema. Use parameterized DuckDB queries and a matching frame evaluator. Test quoted string IDs, nulls, parentheses, membership and two-column labels on the same fixture. The source receives only the required projections and compatible predicates.

Store stable keys per role before fitting. For temporal data, require that the latest outcome used by any earlier partition predates the next partition. Record excluded counts. Apply the same check to calibration, correction and inner validation boundaries. Plan chronological windows from the scoring cutoff backwards and fail on insufficient history. For random or grouped splits, persist seeds and group membership. Splits must be deterministic across input row order.

Fit each new pipeline on the current training portion. Fit preprocessing first, then filter and sample estimator rows. Preserve source IDs through transforms. Fit calibrators on separate predictions. Expose only prediction-time data to the fitted pipeline. Score the raw fixture and the reloaded model on an identical ordered batch. Confirm optional diagnostics can be missing while the final metrics remain well defined.

### Building and restoring a consumer wheel

**Package before training.** For a project declaring `components.package`, resolve the owning Python distribution from the installed package or its source project. Fail on ambiguous ownership. Snapshot the package build inputs, including generated files, package data and uncommitted edits. Cache by their content, build settings, pinned build tools and target Python/platform. Exclude run options and external template YAML. Build a regular wheel on a cache miss. Use its SHA-256 as the artifact identity. Restoring the project code from an archive requires no build cache.

**Run the exact build.** Use an isolated worker with that wheel installed, including for a local run launched from an editable checkout. Avoid importing source files from the working directory. For SageMaker, use the wheel retained in the training image. Verify its digest against the request before fitting. Share one build across folds, trials and compatible runs. A missing original wheel blocks publication. Never rebuild from a later working tree during export.

**Write the archive.** Add the whole wheel under `packages/` once. Record its relative path, distribution, version, import package, compatibility tags and SHA-256 in the manifest. Include the registered inference symbols and asset digests. Lock the shared library and required runtime dependencies separately. Record the finished archive digest outside the archive in the run and release records. Built-in-only projects with no consumer package skip wheel handling.

**Verify before preparation or loading.** For a DuckDB URI, use the selected project’s trusted run record. For a file or S3 URI, look up its archive SHA-256 among the project’s trusted model records. A deployment pins the expected digest from its approved [release manifest](design.md#production-releases), so a service can start without a project database. If no trusted record matches, stop before preparing an environment. Copying or syncing bytes alone never grants trust.

Validate the manifest version, allowed member paths, declared sizes, digests and [wheel compatibility tags](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/) before installing or deserializing. Reject unsafe archive members. Pass the same verified bytes to the worker or service.

**Prepare the environment.** The isolated worker provisioner and the deployment process use the same offline installation step. Start with a clean private environment containing the locked dependencies. For a project wheel, install the verified file staged there.

```bash
python -m pip install --no-index --no-deps ./packages/pcfactory_ml-1.0.0-py3-none-any.whl
python -m pip check
```

Verify the installed runtime against the lock. Record the runtime and wheel digests in the environment’s provisioning record. In a fresh process outside the checkout, check that prediction components resolve from the installed package. The default `ml.load(uri)` checks these identities in the active environment and reports any mismatch with the required digests and the isolated loading option. Default loading, inspection and sync never run an installer. [pip install](https://pip.pypa.io/en/stable/cli/pip_install/) · [Python serialization warning](https://docs.python.org/3/library/pickle.html)

**Acceptance tests.** Remove the source checkout and build cache. Restore the wheel offline from a DuckDB export in a clean runtime and compare predictions with the training fixture. Repeat from the S3 archive. Verify one build across folds and YAML changes, a cache miss after editing an import, and rejection of a missing, modified or incompatible wheel before importing model code. Check two different builds with the same version in separate workers. A project using only built-ins must pass without a wheel.

### Loading in an isolated worker

1. Both `ml.load(uri, isolated=True)` and the project handle’s `load` use the same artifact verification as default loading. Compute the environment key from the SHA-256 of `environment.lock` and the exact wheel SHA-256, using `null` for a project without a wheel. The lock pins Python, platform, the shared library and all inference dependencies with their hashes.
2. Reuse a verified environment under that key. On a miss, prepare a private environment from the matching local interpreter, locked dependency files and bundled wheel. Retain the dependency files from local training for reuse. Report missing prerequisites by name and version. Never fall back to the editable checkout. Serialize preparation per key and publish the environment atomically after verification.
3. Start a fresh worker per handle with the prepared interpreter. Load the verified archive once using the in-process loader. Exchange schema, keyed batches, inference context, predictions and errors through the public data contracts. Keep fitted objects in the worker. Cache only environments.
4. Support `close()` and context manager cleanup, including on exceptions. Release temporary model files when the worker exits. If it dies during prediction, report the failure to the caller.

**Acceptance tests.** From an editable checkout, train and reload with `isolated=True` without changing the caller’s packages or imports. Match the in-process schema, keys and predictions. Load two models with the same environment key concurrently and verify one preparation and distinct fitted states. Change only evaluator code without changing the package version and verify the new wheel uses a separate environment. Change only the runtime lock and repeat. Exercise offline reuse, interrupted preparation, missing dependencies and cleanup after a prediction error.

### Verifying a production release

Rehearse the [release workflow](design.md#production-releases) locally with the synthetic fixture. The deployment process reads an immutable manifest by release ID from the trusted release store. Reject unknown versions, a reused ID with changed contents, mutable image tags and digest mismatches. Check the pinned inference image against the archive’s runtime lock, then prepare the project wheel as above. A training run or leaderboard entry alone cannot authorize deployment.

Start the service with the prepared environment and verified model. Call `ml.load` once and compare the output schema, ordered keys and predictions with frozen reference outputs. Record the release ID, fixture version, tolerance and result. Keep the previous release active if verification or prediction fails.

**Acceptance tests.** With no project database available, promote release A, then B with a different model and image. Redeploy A with its original digests and reproduce its predictions without rebuilding. Independently change the model bytes, image digest and expected output in failure tests. Each failed candidate must leave the active release unchanged.

### Persistence and read API

Start with one migration for run metadata, scalar metrics, table descriptors, artifact chunks, task rows and sync receipts. Extend it through explicit versioned migrations as later tasks arrive. Use the logical names in [the storage design](design.md#what-is-stored). Include a schema version on every manifest and a separate version on every model codec.

- Persist a unique `run_id`, a unique request ID, the resolved plan and a deterministic score fingerprint. Use unique keys per scalar, fold, point, step and finding. Keep numerical scores at full precision.
- Persist every local model as a complete `model.tar.gz` inside DuckDB. Local training and S3 sync use the same writer. Commit the artifact record and ordered `BLOB` chunks with the run. Verify chunk sequence, byte length and SHA-256 before loading or exporting. Return `model_uri=None` for tasks that only emit reports. Check project ownership for project-relative database URIs.
- Round-trip an archive spanning multiple chunks. Close the database, remove access to the original input and reopen offline. Compare predictions and confirm that only explicit export leaves a standalone archive. Check that the export matches the original bytes and a second sync reuses the chunks.
- Coordinate DuckDB opens and commits with a per-project interprocess lock. Never hold that lock during a fit, network request or agent analysis. Stage remote data privately and check the manifest again inside the transaction. A failed import preserves previously verified data.
- Resolve paths and file, DuckDB and S3 URIs through one resolver. Verify the manifest and trusted origin before invoking any Python object codec. Pin the inference environment and retain compatible wheels. Legacy archives without the new manifest require an explicit project importer.
- Test reloading after process restart, a missing inference component, changed bytes, rollback after interrupted storage, missing output tables, concurrent submissions and an invalid artifact version. Verify that a renamed export still matches its trusted digest and an unknown archive fails in both modes before any installation or project import.

**Exit criteria.** A clean checkout of the fixture project can run local training without cloud access, query metrics without loading model bytes, reload in both modes, rehearse release and rollback locally, and repeat a request without duplicating rows. Prove that invoking the CLI and Python API with identical flags produces the same resolved plan.

## Milestone 2 — Model families and output correction

See the [local model guide](models.md) for the runnable interfaces and the [public tests](../tests/api/test_model_reports.py) for the acceptance cases.

1. Expand the tested multiclass and regression contracts with CatBoost, LightGBM, XGBoost, production calibration, per-fit history and feature importance. Pin feature order, target scale, supported weights and positive-class mapping. Add the simple built-in tabular MLP after the common estimator contract passes for the conventional models.
2. Use a synthetic composite predictor with frozen downstream assets. Check key alignment, routing and prediction parity after reload in both modes.
3. Fit the optional correction on strictly earlier, fully observed raw forecasts from the same frozen pipeline. Compare global, grouped and uncorrected paths on subsequent validation periods. Use a separate leaderboard version if the correction policy is fixed differently. A new version needs prospective evidence of improvement. Retain the identity path for rollback.

**Exit criteria.** A model can predict without importing training-only evaluators or installing their optional dependencies. Optional correction is reproducible after reload and uses no labels at inference. Changing only a segment report leaves the fitted model and original score intact.

## Milestone 2.5 — Native Python composition

Agents use YAML and structured CLI commands for reproducible experiments. Developers use the [same components directly](python.md) to try a fit, write an extension or compare models in a notebook. Project registration is needed when publishing an extension for discovery and managed execution.

- Let one pipeline accept a problem definition, stage instances and typed column groups. Share preprocessing, fit order and output validation with the project factory. Keep native frameworks optional and Torch networks modular.
- Return a fitted private copy and per-fit diagnostics from `Trainer.fit` for both constructor styles. Offer explicit `fit_in_place` for an owned recipe. Preserve registered trainers returning diagnostics on the supplied fitted model. Share one score implementation for metric objects, registered scalar functions and business evaluators. Preserve the public `Evaluator` contract.
- Reuse the verified archive, lock and stage codecs for explicit standalone files. Require independent trust and direct authors of custom inference stages to the managed wheel workflow.
- Run the [CatBoost notebook](../examples/train_catboost.ipynb), [manual comparison](../examples/compare_models.ipynb) and [custom component handoff](../examples/project_component.ipynb). Compare the CLI and Python fits on identical sessions in the [visits fixture](../tests/fixtures/visits/templates/visits.yaml).

**Exit criteria.** Discover, validate, train, inspect and replay through the CLI. The [parity tests](../tests/api/test_native_parity.py) must reproduce keyed predictions, scores and fitted behavior after reload. Run both installed-wheel suites before starting experiment work. See [the evidence](checkpoint.md#milestone-25-native-python-checks).

## Milestone 3 — Search, shared ranking and agents

The [local walkthrough](experiments.md#compare-the-search-with-training) uses one fold executor for tuning, selection and curves. The [integration checks](checkpoint.md#milestone-3-local-workflows) cover dispatch, queries, ranking and tracking against the [shared summaries](../tests/fixtures/experiments/summaries-v1.json) and real fits. Each task contributes one summary under its task name. Keep history and feature importance separate from final decision metrics. Enforce the requested output scope when temporary fits are discarded.

- Freeze the test key, label, score weight and evaluation context digest. Run candidate selection on validation. After selection, report one mean of the selected models’ shared-test metrics. Verify incomplete folds cannot rank. Preserve individual test scores and the sample standard deviation.
- Add W&B publication behind the tracking interface. Use one tracker writer per attempt. Reconcile failures by ID, preserve disabled leaderboard flags, and keep local and remote standings consistent. Test that a later report links to its source without competing.
- Implement local result inspection, scoped sync, comparison and findings. Record authored claims separately from calculated evidence. Verify the [agent retrieval workflow](design.md#how-agents-retrieve-results) with concurrent clients and a stale local database.
- Add the shared skill content and client discovery files. Simulate two competitors running the same template with different seeds, a retried request, a missing metric and one opted-out task. Validate rank, eligibility, attempt accounting and finding provenance.

**Exit criteria.** One fixture shows a train row, a CV row, one winning search row and a diagnostic row. CLI, DuckDB and W&B agree on the score, direction, comparison identity and selected point of each eligible entry.

## Milestone 4 — AWS packaging and cloud parity

**Complete for CPU training.** The [cloud workflow](cloud.md) covers the installed CLI and Python API. See the [Milestone 4 record](checkpoint.md#milestone-4-cpu-parity) for the live SageMaker comparison, repeated sync and independent recovery checks.

### How consumer code reaches SageMaker

The shared library publishes a CPU base image and a compatible GPU variant. Each consumer builds a thin image containing its own wheel and pinned dependencies. The container starts with the resolved project configuration, including `components.package`. It imports the same category exports as local Python. Publish the image to ECR and pass the resulting image URI to SageMaker. [AWS custom training containers](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-training-algo-dockerfile.html)

```yaml
# Additional fields in mlproject.yaml
images:
  cpu:
    base: machine-learning-lib-cpu:1.0.0
    repository: pcfactory-ml-cpu
    receipt: images/cpu.json
  torch-gpu:
    base: machine-learning-lib-gpu:1.0.0
    repository: pcfactory-ml-gpu
    receipt: images/torch-gpu.json
```

```dockerfile
# Illustrative project image. The build supplies a resolved base image digest.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
COPY wheelhouse/ /opt/wheelhouse/
COPY requirements.lock /opt/requirements.lock
RUN python -m pip install --no-index --find-links=/opt/wheelhouse --require-hashes -r /opt/requirements.lock
```

The lock includes the project distribution and its dependencies for the target platform. Retain the exact consumer wheel in `/opt/wheelhouse/` for the archive writer. Match it by the digest recorded in the request. The base provides the shared library and the SageMaker entry point. Verify the lock against the installed environment after the build. Exclude datasets and credentials from the image context.

```bash
ml image build --profile cpu-small
ml image push --profile cpu-small
ml validate sales14.trees --task cross_validation --profile cpu-small --no-leaderboard --show-resolved
```

Build an image when the base, dependencies or consumer code changes. Reuse its pinned digest across YAML variations. In a fresh process inside the image, outside the source checkout, import the installed wheel’s categories and compare the exported names, kinds and Python paths with the expected catalog. Include category `__init__.py` files in the wheel. Validate the chosen adapters against the image dependencies before submission. The submitted plan records the base and final image digests, consumer wheel digest, component versions, input manifest and resolved task options. The worker checks these identities before a fit.

### Cloud lifecycle

Stage the request in S3 under its run ID. Use a deterministic provider job name derived from the request ID. On retry, reconcile with the existing job before submitting another. Preserve the job handle when the caller disconnects. Validate resources and maximum runtime at dispatch.

Publish run files first and a completion manifest last. The manifest includes required outputs, sizes, row counts, object revisions and checksums. A tracking interruption leaves a pending publication that can be retried from the verified summary. A cancelled job keeps its attempt and failure details. Synchronization imports the result into DuckDB without allocating another run.

**Exit criteria.** One small, explicitly authorized SageMaker job reproduces a seeded local fixture within documented tolerances. A fresh machine can sync and inspect it offline. A repeated sync imports no duplicate artifacts. A missing component or stale category export fails validation before paid training.

## Release gates

- **Serving.** Pass both loading modes and the local release rehearsal. Verify the whole wheel, locked environment, release digests and rollback behavior.
- **Model compatibility.** Keep a saved bundle per supported codec generation. A change must restore those fixtures or supply an explicit migration. Test clean-environment inference and offline loading of project assets.
- **Failure recovery.** Interrupt submission, training, artifact write, tracking and local import independently. Check that replay recovers the same attempt or explicitly creates a new one when another fit is required.
- **Evidence.** Record the command, fixture version, expected output and observed differences for every gate. Mark a milestone complete only when its normal public entry points pass.

## Consumer migrations

Begin these checks separately when each project adopts the library. They apply to that migration and do not gate the shared library release. Keep the project source trees separate. Record original, converted and normalized configurations, preserve versioned import fixtures and report unsupported legacy fields by path.

- **Fortify.** Adapt one binary template. Compare identical keyed fixtures through both paths, preserving amount weighting and operating-point tie rules.
- **PC Factory.** Compare a Python 3.11 consumer image with the existing 3.9 image. If a legacy model cannot load, keep the old predictor isolated and use keyed reference predictions for offline comparison. Recover the missing template parent or document the reconstructed fixture. Test class-bin conversion, regression inverse transform, threshold boundaries and clipping. Package the two frozen downstream predictors before shipping. Preserve forecast date and branch identity.
- **PC Factory forecast baseline.** Before enabling correction, align 14-day forecasts with completed observations by forecast origin. Compare mean signed error, MAE, unit totals, zero forecasts with sales and coverage by department. Report budget-adjusted results separately.

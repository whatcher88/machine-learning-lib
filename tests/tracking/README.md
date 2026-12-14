# Tracking integration

Use the existing project discovery and resolution paths for both a YAML invocation and a managed Python run. All query functions return JSON-compatible values. They take the project-bound `ResultStore` returned by `api.locations.result_store(project)`. No SDK loads on a local read.

| CLI or worker operation | Hook in `machine_learning_lib.tracking` |
| --- | --- |
| After `store.persist` or `store.fail`, or on explicit publication retry | `publish(store, tracker, run_id)` |
| Verify a provider copy without writing it | `reconcile(store, tracker, run_id)` |
| Offline observation | `tracking_state(store, run_id)` |
| Database status | `db_status(store)` |
| Latest successful matches | `list_runs(store, template=template, task=task, status="completed", limit=5)` |
| Inspect by ID, including freshness | `lookup_run(store, run_id)` |
| Compare two pinned results | `compare_runs(store, baseline_run_id, run_id)` |
| Selected test and validation evidence | `fold_summary(store, run_id)` |
| Record a report and retrieve its history | `record_finding(store, run_id, finding)`, then `findings(store, run_id)` |
| Publish a recorded review separately | `publish(store, tracker, run_id, finding_id=finding_id)` |
| Sync a verified result | `sync_runs(store, source, run_id=run_id, tracker=tracker)` or `sync_runs(store, source, template=template, task=task)` |

Persist the resolved `log_to_leaderboard` boolean in the plan before reservation. Include `leaderboard.name`, `leaderboard.version`, `agent`, `actor`, `experiment_label`, `parent_run_id`, `hypothesis`, `git_revision`, `package_versions` and `dataset_tag` when available. The tracker carries the persisted headline and optional `diagnostics.ranking` unchanged. Runtime cost and usage come from `diagnostics.cost` and `diagnostics.resource_usage`. Ranking can consume the returned confirmation state separately. A publication retry never starts a fit.

Use `WandbTracker(entity=...)` only for a configured provider. The optional SDK must be installed in the publishing process. A tracker implements `lookup(project_name, run_id) -> dict | None` and `write(record) -> None`. The offline double in [conftest.py](conftest.py) illustrates these calls. Scope one writer to the project store and attempt ID. Receipts and locks live alongside the database in `<database>.tracking/`. Keep them with the database across restarts. A lost acknowledgement leaves a pending receipt. Repeat the same call to check for the remote record first. A disputed receipt requires investigation. Never rank on a provider response alone.

A trusted [SyncSource](../../src/machine_learning_lib/tracking/sync.py) supplies manifests, staged payloads and ordered reports. It can return the original resolved plan to `StagedRun`. Scope discovery to the selected template and optional task. A sync reads the provider only when supplied. It never creates a provider run. Supply referenced baselines before importing reports that cite them.

## JSON examples

The first object is report input for the shared fixture. Supply selectors for measured evidence. The second is the full stored response for that input.

```json
{"finding_id":"cv-review-1","author":"worker-2","baseline_run_id":"baseline","hypothesis":"More folds might stabilize test error.","evidence":{"metric":"test/units_mae"},"conclusion":"The mean error increased slightly."}
```

```json
{"run_id":"cv","finding_id":"cv-review-1","author":"worker-2","baseline_run_id":"baseline","hypothesis":"More folds might stabilize test error.","evidence":{"metric":"test/units_mae","baseline":1.14,"candidate":1.15,"delta":0.010000000000000009},"conclusion":"The mean error increased slightly."}
```

Selected fields from a comparison of the fixture's baseline and diagnostic follow. A missing decision score has no delta.

```json
{"baseline":{"run_id":"baseline","task":"train"},"candidate":{"run_id":"diagnostic","task":"adversarial_validation","headline":null},"split":"test","mismatches":["missing_headline"],"delta":null}
```

## Shared integration boundaries

The publishing environment needs an optional `wandb` dependency for live use. `WandbTracker().client` raises `ImportError` with the core lock. The fake exercises the SDK surface including `reinit="create_new"`, exact run ID lookup and versioned artifacts. No live provider was used.

The v1 store reuses the ID of a failed fit. Reproduce with a fresh request and store.

```python
first, _ = store.reserve(request, plan)
store.fail(first, "fit interrupted")
retry, _ = store.reserve(request, plan, retry_failed=True)
assert first != retry  # Fails on the integration base.
```

For a new fit, integration needs an attempt-aware `reserve(request, plan, *, retry_failed=False) -> tuple[str, bool]` that preserves the first run and returns a new ID. The fixture test uses two temporary stores to exercise both attempts against one provider. Reusing a published ID with changed evidence yields a disputed receipt.

The current store imports completed manifests. A failed attempt can already be queried, reported and published locally. Sync of a remote failure would need a verified failed-attempt import in the shared store. For now `store.get_manifest(failed_id)` raises `KeyError`. A matching receipt refresh uses the store's existing transactional finding and receipt helpers. No schema migration is included.

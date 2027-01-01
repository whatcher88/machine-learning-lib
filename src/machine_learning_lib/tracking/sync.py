"""Import a trusted source by scope, never from an unverified tracker summary."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from ..results import ResultStore, _receipts
from ..results._tables import digest
from ..types import ResolvedRequest, TaskResult
from .publication import Tracker, publish
from .records import evidence_selectors


@dataclass(frozen=True)
class StagedRun:
    request: ResolvedRequest
    result: TaskResult
    plan: dict | None = None
    archive: bytes | None = None


class SyncSource(Protocol):
    """Project-bound reader. Fetch the payload only after checking the manifest."""

    def discover(self, *, template: str, task: str | None) -> Iterable[str]: ...
    def manifest(self, run_id: str) -> dict: ...
    def fetch(self, run_id: str) -> StagedRun: ...
    def findings(self, run_id: str) -> Iterable[dict]: ...


def _refresh(store, manifest, reports, template):
    """A matching receipt permits a metadata-only sync under the store's lock."""
    if not store.path.is_file():
        return False
    run_id = manifest["run_id"]
    with store._connection(write=True) as db:
        row = db.execute(
            "SELECT template, manifest_sha256 FROM runs JOIN sync_state USING (run_id) "
            "WHERE run_id=? AND status='completed'",
            [run_id],
        ).fetchone()
        if not row or row[1] != digest(manifest):
            return False
        if template is not None and row[0] != template:
            raise ValueError("Source template outside requested scope")
        for report in reports:
            _receipts.record_finding(db, run_id, report)
        _receipts.commit_receipt(db, manifest)
        return True


def _import(store, source, run_id, template, task):
    manifest = source.manifest(run_id)
    if manifest["run_id"] != run_id or manifest["project_name"] != store.project_name:
        raise ValueError("Unexpected source identity")
    if task is not None and manifest["task"] != task:
        raise ValueError("Source task outside requested scope")
    reports = [evidence_selectors(report) for report in source.findings(run_id)]
    if _refresh(store, manifest, reports, template):
        return "refreshed"
    payload = source.fetch(run_id)
    if template is not None and payload.request.model_name != template:
        raise ValueError("Source template outside requested scope")
    store.import_run(
        run_id,
        payload.request,
        payload.result,
        plan=payload.plan,
        archive=payload.archive,
        manifest=manifest,
        findings=reports,
    )
    return "imported"


def sync_runs(
    store: ResultStore,
    source: SyncSource,
    *,
    run_id: str | None = None,
    template: str | None = None,
    task: str | None = None,
    tracker: Tracker | None = None,
) -> list[dict]:
    """Sync one ID or a template scope. Leave other runs queryable on failure."""
    if run_id:
        if template is not None or task is not None:
            raise ValueError("Specify either run_id or template with optional task")
        ids = [run_id]
    elif template:
        ids = dict.fromkeys(source.discover(template=template, task=task))
    else:
        raise ValueError("Expected a run_id or template")
    results = []
    for key in ids:
        try:
            status = _import(store, source, key, template, task)
        except Exception as exc:  # noqa: BLE001 - report each unavailable source separately
            # Fetch failures and unchanged-manifest conflicts happen outside
            # import_run. Retain the last verified digest, revision and time.
            error = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            with store._connection(write=True) as db:
                db.execute(
                    "INSERT INTO sync_state(run_id, last_error) VALUES (?, ?) "
                    "ON CONFLICT(run_id) DO UPDATE SET last_error=excluded.last_error",
                    [key, error],
                )
            status = "pending"
        row = {"run_id": key, "status": status, "sync": store.sync_state(key)}
        if status != "pending":
            row["experiment_id"] = store.get_run(key).experiment_id
        if tracker is not None and status != "pending":
            # A run that its own job already sent is only checked here.
            row["tracking"] = publish(store, tracker, key)
            row["reports"] = [
                publish(store, tracker, key, finding_id=f["finding_id"])
                for f in store.findings(key)
            ]
            segments = [
                publish(store, tracker, key, definition=definition)
                for _, definition in store.segment_reports(key)
            ]
            if segments:
                row["segments"] = segments
        results.append(row)
    return results

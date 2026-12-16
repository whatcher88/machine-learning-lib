"""Create-only findings and receipts for imports staged outside DuckDB."""

import json

from ._tables import canonical, digest


def _run(db, run_id):
    row = db.execute(
        "SELECT status, summary FROM runs WHERE run_id=?",
        [run_id],
    ).fetchone()
    if not row:
        raise KeyError(f"Unknown run {run_id!r}")
    if row[0] == "running":
        raise ValueError(f"Run {run_id!r} is still running")
    return json.loads(row[1]) if row[1] else {"metrics": {}, "outputs": {}}


def record_finding(db, run_id: str, finding: dict) -> dict:
    key = finding.get("finding_id")
    if not isinstance(key, str) or not key.strip() or finding.get("run_id", run_id) != run_id:
        raise ValueError("Expected a finding ID and matching run ID")
    if not (finding.get("author") or finding.get("agent")):
        raise ValueError("Expected an attributed finding")
    previous = finding.get("supersedes")
    if previous and (
        key == previous
        or not db.execute(
            "SELECT 1 FROM findings WHERE run_id=? AND finding_id=?",
            [run_id, previous],
        ).fetchone()
    ):
        raise ValueError("Expected a previous finding for the same run")
    candidate = _run(db, run_id)
    baseline = _run(db, finding["baseline_run_id"]) if finding.get("baseline_run_id") else None
    evidence = dict(finding.get("evidence", {}))
    if metric := evidence.get("metric"):
        evidence["candidate"] = candidate["metrics"][metric]
        if baseline:
            evidence["baseline"] = baseline["metrics"][metric]
            evidence["delta"] = evidence["candidate"] - evidence["baseline"]
    for table in evidence.get("tables", ()):
        if table not in candidate["outputs"] or candidate["outputs"][table]["format"] != "duckdb":
            raise ValueError(f"Unknown evidence table {table!r}")
    report = {**finding, "run_id": run_id, "evidence": evidence}
    serialized = canonical(report)
    previous = db.execute("SELECT report FROM findings WHERE finding_id=?", [key]).fetchone()
    if not previous:
        db.execute(
            "INSERT INTO findings(finding_id, run_id, report) VALUES (?, ?, ?)",
            [key, run_id, serialized],
        )
    elif previous[0] != serialized:
        raise ValueError(f"Finding {key!r} conflict. Use a new ID and supersedes")
    return report


def manifest(db, run_id: str) -> dict:
    row = db.execute(
        """
        SELECT project_name, request_id, request_hash, task, summary, started_at::VARCHAR, finished_at::VARCHAR,
               backend, attempt, retry_of
        FROM runs WHERE run_id=? AND status='completed'
    """,
        [run_id],
    ).fetchone()
    if not row:
        raise KeyError(f"No completed run {run_id!r}")
    (
        project,
        request_id,
        request_hash,
        task,
        summary,
        started,
        finished,
        backend,
        attempt,
        retry_of,
    ) = row
    summary = json.loads(summary)
    return {
        "schema_version": 1,
        "project_name": project,
        "request_id": request_id,
        "run_id": run_id,
        "task": task,
        "request_sha256": request_hash,
        "summary_sha256": digest(summary),
        "outputs": summary["outputs"],
        "started_at": started,
        "finished_at": finished,
        "revision": "1",
        **(
            {"attempt": attempt, "retry_of": retry_of}
            if backend == "sagemaker" or attempt > 1
            else {}
        ),
    }


def check_manifest(source, run_id, request, request_hash, summary):
    if type(source.get("schema_version")) is not int or source["schema_version"] != 1:
        raise ValueError("Unsupported sync manifest version")
    if not source.get("revision") or not source.get("started_at") or not source.get("finished_at"):
        raise ValueError("Incomplete sync manifest")
    expected = {
        "run_id": run_id,
        "project_name": request.project_name,
        "request_id": request.request_id,
        "task": request.task,
        "request_sha256": request_hash,
        "summary_sha256": digest(summary),
        "outputs": summary["outputs"],
    }
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f"Sync manifest mismatch for {key}")


def commit_receipt(db, source):
    db.execute(
        """
        INSERT INTO sync_state VALUES (?, ?, ?, current_timestamp, NULL)
        ON CONFLICT (run_id) DO UPDATE SET manifest_sha256=excluded.manifest_sha256,
            revision=excluded.revision, last_success=excluded.last_success, last_error=NULL
    """,
        [source["run_id"], digest(source), str(source["revision"])],
    )

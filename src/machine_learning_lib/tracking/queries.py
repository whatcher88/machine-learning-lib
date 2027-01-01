"""Bounded local reads for both CLI and Python callers."""

import json
import math

from ..results import ResultStore
from .publication import pending_publications, tracking_state
from .records import (
    evidence_selectors,
    outcome_id,
    report_id,
    run_summary,
    segments_id,
)


def db_status(store: ResultStore) -> dict:
    """An empty project is a valid starting point for scoped sync."""
    status = {
        "project_name": store.project_name,
        "schema_version": None,
        "last_sync": None,
        "pending_imports": [],
        "pending_publications": pending_publications(store),
    }
    if not store.path.is_file():
        return status
    with store._connection() as db:
        status["schema_version"] = db.execute(
            "SELECT version FROM store_info"
        ).fetchone()[0]
        status["last_sync"] = db.execute(
            "SELECT max(last_success)::VARCHAR FROM sync_state"
        ).fetchone()[0]
        status["pending_imports"] = [
            {"run_id": run_id, "error": error}
            for run_id, error in db.execute(
                "SELECT run_id, last_error FROM sync_state WHERE last_error IS NOT NULL "
                "ORDER BY run_id"
            ).fetchall()
        ]
    return status


def never_sent(store: ResultStore) -> dict:
    """Finished runs, findings and conclusions without any receipt, by the IDs to publish.

    A run made before tracking was turned on is one example. Interrupted publications
    have a receipt, so they are in pending_publications instead. Reports by segment without
    one are under segments, which is only there when it has some.
    """
    if not store.path.is_file():
        return {"runs": [], "findings": [], "experiments": []}
    with store._connection() as db:
        runs = db.execute(
            "SELECT run_id FROM runs WHERE status<>'running' ORDER BY run_id"
        ).fetchall()
        reports = db.execute(
            "SELECT run_id, finding_id FROM findings ORDER BY created_at, finding_id"
        ).fetchall()
        closed = db.execute(
            "SELECT experiment_id FROM experiments WHERE status<>'open' ORDER BY experiment_id"
        ).fetchall()
    unsent = {
        "runs": [key for (key,) in runs if tracking_state(store, key) is None],
        "findings": [
            {"run_id": key, "finding_id": finding}
            for key, finding in reports
            if tracking_state(store, report_id(store, key, finding)) is None
        ],
        "experiments": [
            key for (key,) in closed if tracking_state(store, outcome_id(store, key)) is None
        ],
    }
    segments = [
        {"run_id": key, "definition": definition}
        for key, definition in store.segment_reports()
        if tracking_state(store, segments_id(store, key, definition)) is None
    ]
    if segments:
        unsent["segments"] = segments
    return unsent


def list_runs(
    store: ResultStore,
    *,
    run_id: str | None = None,
    template: str | None = None,
    task: str | None = None,
    experiment_id: str | None = None,
    experiment_label: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """Newest completions first, with a deterministic run ID tie-break."""
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("Expected a limit between 1 and 1000")
    if not store.path.is_file():
        return []
    conditions = {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "template": template,
        "task": task,
        "status": status,
        "json_extract_string(plan, '$.experiment_label')": experiment_label,
    }
    filters = {k: v for k, v in conditions.items() if v is not None}
    where = " AND ".join(f"{key}=?" for key in filters) or "true"
    details = ""
    if experiment_id is not None:
        details = (
            "attempt, retry_of, failure, json_extract_string(plan, '$.agent') AS agent, "
            "json_extract_string(summary, '$.selected_point') AS selected_point, "
            "json_extract(summary, '$.metrics') AS metrics, "
            "json_extract(summary, '$.headline') AS headline, "
        )
    with store._connection() as db:
        cursor = db.execute(
            "SELECT run_id, request_id, experiment_id, template, task, status, backend, "
            f"{details}json_extract_string(plan, '$.experiment_label') AS experiment_label, "
            "finished_at::VARCHAR AS completed_at, sync_state.last_success::VARCHAR AS last_sync, "
            "sync_state.last_error AS sync_error FROM runs LEFT JOIN sync_state USING (run_id) "
            f"WHERE {where} ORDER BY finished_at DESC NULLS LAST, run_id DESC LIMIT ?",
            [*filters.values(), limit],
        )
        columns = [field[0] for field in cursor.description]
        rows = [dict(zip(columns, values)) for values in cursor.fetchall()]
    if details:
        for row in rows:
            row["metrics"] = json.loads(row["metrics"]) if row["metrics"] else {}
            row["headline"] = json.loads(row["headline"]) if row["headline"] else None
    return rows


def lookup_run(store: ResultStore, run_id: str) -> dict:
    """Keep provider confirmation, import freshness and authored reports separate."""
    return {
        **run_summary(store, run_id),
        "tracking": tracking_state(store, run_id),
        "sync": store.sync_state(run_id),
        "report_pending": not store.findings(run_id),
    }


def _differences(left, right):
    if left["status"] != "completed" or right["status"] != "completed":
        return ["unfinished"]
    a, b = left["headline"], right["headline"]
    if not a or not b:
        return ["missing_headline"]
    reasons = [
        key for key in ("leaderboard", "leaderboard_version") if left[key] != right[key]
    ]
    if left["fingerprints"].get("scoring") != right["fingerprints"].get("scoring"):
        reasons.append("scoring_fingerprint")
    if not a["comparability_key"] or not b["comparability_key"]:
        reasons.append("unverified")
    elif a["comparability_key"] != b["comparability_key"]:
        reasons.append("comparability_key")
    for key in ("metric", "direction"):
        if a[key] != b[key]:
            reasons.append(key)
    for row, score in ((left, a), (right, b)):
        measured = row["metrics"].get(f"test/{score['metric']}")
        if (
            measured is None
            or measured != score["value"]
            or not math.isfinite(measured)
        ):
            reasons.append("missing_or_inconsistent_test_metric")
            break
    return reasons


def compare_runs(store: ResultStore, baseline_run_id: str, run_id: str) -> dict:
    """Compare pinned decision scores. Never infer a comparison key or a standing."""
    baseline = lookup_run(store, baseline_run_id)
    candidate = lookup_run(store, run_id)
    differences = _differences(baseline, candidate)
    return {
        "baseline": baseline,
        "candidate": candidate,
        "split": "test",
        "mismatches": differences,
        "delta": None
        if differences
        else candidate["headline"]["value"] - baseline["headline"]["value"],
    }


def fold_summary(store: ResultStore, run_id: str) -> dict:
    """Inspect the selected fits only, preserving validation and test separately."""
    run = store.get_run(run_id)
    score = run.headline
    if not score or score.aggregation != "mean":
        raise ValueError("Expected a selected fold mean")
    folds = run.table("folds")
    folds = folds.loc[folds["point_id"] == run.selected_point].sort_values("fold")
    planned = (
        store.get_plan(run_id)
        .get("options", {})
        .get("parameters", {})
        .get("folds", score.fits)
    )
    if score.fits != planned or folds["fold"].tolist() != list(range(planned)):
        raise ValueError("Incomplete selected folds")
    metric = f"test/{score.metric}"
    if metric not in folds or not all(math.isfinite(x) for x in folds[metric]):
        raise ValueError("Missing fold score")
    scores = folds[metric].tolist()
    worst = max if score.direction == "min" else min
    return {
        "run_id": run_id,
        "selected_point": run.selected_point,
        "metric": metric,
        "direction": score.direction,
        "test_mean": score.value,
        "test_std": score.std,
        "validation_mean": run.metrics.get(f"validation/{score.metric}"),
        "test_scores": scores,
        "worst_fold": scores.index(worst(scores)),
        "worst_value": worst(scores),
    }


def record_finding(store: ResultStore, run_id: str, finding: dict) -> dict:
    """Accept claims and evidence selectors. The store fills all measured fields."""
    report = evidence_selectors(finding)
    metric = report["evidence"].get("metric")
    if metric and (baseline := report.get("baseline_run_id")):
        comparison = compare_runs(store, baseline, run_id)
        headline = comparison["candidate"]["headline"]
        if comparison["mismatches"] or metric != f"test/{headline['metric']}":
            raise ValueError("Expected a comparable baseline and test objective")
    return store.record_finding(run_id, report)


def findings(store: ResultStore, run_id: str) -> list[dict]:
    """Return the audit trail, including corrections and superseded interpretations."""
    store.get_run(run_id)
    reports = store.findings(run_id)
    superseded = {r.get("supersedes") for r in reports}
    return [{**r, "superseded": r["finding_id"] in superseded} for r in reports]

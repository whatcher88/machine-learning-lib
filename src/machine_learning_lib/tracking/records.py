"""JSON records from persisted attempts. No configuration resolution or ranking here."""

from dataclasses import asdict
from datetime import UTC

from ..config._identity import _without_credentials
from ..results import ResultStore
from ..results._segments import by_run
from ..results._tables import digest

_LOCAL = {"artifacts", "failure", "resources"}


def _summary(store, run_id, plan):
    run = store.get_run(run_id)
    # The result type does not expose the store's timestamps.
    with store._connection() as db:
        started, finished = db.execute(
            "SELECT timezone('UTC', started_at), timezone('UTC', finished_at) FROM runs WHERE run_id=?",
            [run_id],
        ).fetchone()
    board = plan.get("leaderboard") or {}
    source = plan.get("source_run_id") or run.diagnostics.get("source_run_id")
    replay = run.task == "evaluate" and source is not None
    enabled = plan.get("log_to_leaderboard", board.get("enabled", False))
    return {
        "run_id": run_id,
        "request_id": run.request_id,
        "experiment_id": run.experiment_id,
        "project_name": run.project_name,
        "template": run.template,
        "task": run.task,
        "profile": run.profile,
        "backend": run.backend,
        "status": run.status,
        "failure": run.diagnostics.get("failure"),
        "started_at": started.replace(tzinfo=UTC).isoformat(),
        "finished_at": finished.replace(tzinfo=UTC).isoformat() if finished else None,
        "duration_seconds": (finished - started).total_seconds() if finished else None,
        "source_run_id": source,
        "agent": plan.get("agent"),
        "actor": plan.get("actor"),
        "experiment_label": plan.get("experiment_label"),
        "leaderboard": board.get("name"),
        "leaderboard_version": board.get("version"),
        "log_to_leaderboard": enabled is True
        and bool(board.get("name"))
        and not replay,
        "ranking": run.diagnostics.get("ranking", plan.get("ranking")),
        "selected_point": run.selected_point,
        "headline": asdict(run.headline) if run.headline else None,
        "metrics": dict(run.metrics),
        "artifacts": {k: asdict(v) for k, v in run.artifacts.items()},
        "fingerprints": plan.get("fingerprints", {}),
        "seed": plan.get("trainer", {}).get("seed"),
        "resources": plan.get("resources"),
        "resource_usage": run.diagnostics.get("resource_usage"),
        "cost": run.diagnostics.get("cost"),
    }


def run_summary(store: ResultStore, run_id: str) -> dict:
    """Describe one attempt without returning its model, tables or partition keys."""
    return _summary(store, run_id, store.get_plan(run_id))


def _published(row, plan):
    # Publish results only. The recipe, machine settings, file addresses and error
    # text stay in the local database, and config_sha256 identifies that recipe.
    results = {k: v for k, v in row.items() if k not in _LOCAL}
    return _without_credentials(
        {
            **results,
            "config_sha256": digest(plan),
            "dataset": plan.get("dataset_tag") or plan.get("snapshot"),
            "parent_run_id": plan.get("parent_run_id"),
            "hypothesis": plan.get("hypothesis", plan.get("experiment", {}).get("hypothesis")),
            "git_revision": plan.get("git_revision"),
        }
    )


def start_record(store: ResultStore, run_id: str) -> dict:
    """Describe a reserved attempt before it has any scores."""
    plan = store.get_plan(run_id)
    return _published(_summary(store, run_id, plan), plan)


def report_id(store: ResultStore, run_id: str, finding_id: str) -> str:
    return "report-" + digest([store.project_name, run_id, finding_id])


def outcome_id(store: ResultStore, experiment_id: str) -> str:
    return "experiment-" + digest([store.project_name, experiment_id])


def segments_id(store: ResultStore, run_id: str, definition: str) -> str:
    return "segments-" + digest([store.project_name, run_id, definition])


def segments_record(store: ResultStore, run_id: str, definition: str) -> dict:
    """Describe the scores by segment of a run under one definition. It holds no time."""
    plan = store.get_plan(run_id)
    scores = by_run(store.segment_scores([run_id], definition))
    if run_id not in scores:
        raise KeyError(f"Run {run_id!r} has no report of the definition {definition!r}")
    return {
        "project_name": store.project_name,
        "template": store.get_run(run_id).template,
        "task": "segments",
        "run_id": segments_id(store, run_id, definition),
        "source_run_id": run_id,
        "definition": definition,
        "scores": scores[run_id],
        "leaderboard": (plan.get("leaderboard") or {}).get("name"),
        "status": "completed",
        "log_to_leaderboard": False,
        "headline": None,
        "metrics": {},
        "selected_point": None,
    }


def publication_record(
    store: ResultStore, run_id: str, *, finding_id: str | None = None
) -> dict:
    """Build a provider-neutral snapshot or an independent, noncompeting review."""
    plan = store.get_plan(run_id)
    row = _summary(store, run_id, plan)
    # Preserve pre-v3 publication digests for plans without an experiment ID.
    if "experiment_id" not in plan:
        row.pop("experiment_id")
    if row["status"] == "running":
        raise ValueError(f"Run {run_id!r} is still running")
    if finding_id is not None:
        reports = {r["finding_id"]: r for r in store.findings(run_id)}
        finding = reports[finding_id]
        return {
            "project_name": store.project_name,
            "template": row["template"],
            "task": "report",
            "run_id": report_id(store, run_id, finding_id),
            "source_run_id": run_id,
            "finding_id": finding_id,
            **({"experiment_id": row["experiment_id"]} if "experiment_id" in row else {}),
            "finding": _without_credentials(finding),
            "leaderboard": row["leaderboard"],
            "status": "completed",
            "log_to_leaderboard": False,
            "headline": None,
            "metrics": {},
            "selected_point": None,
        }

    return _published(row, plan)


def experiment_record(store: ResultStore, experiment_id: str) -> dict:
    """Describe a closed experiment: its question, its conclusion and what comes next."""
    fields = (
        "name", "hypothesis", "agent", "baseline_run_id", "status", "conclusion",
        "best_run_id", "next_experiment",
    )
    with store._connection() as db:
        row = db.execute(
            f"SELECT {', '.join(fields)}, timezone('UTC', created_at), "
            "timezone('UTC', finished_at) FROM experiments WHERE experiment_id=?",
            [experiment_id],
        ).fetchone()
    if row is None:
        raise KeyError(f"Unknown experiment {experiment_id!r}")
    *values, created, finished = row
    outcome = dict(zip(fields, values, strict=True))
    if outcome["status"] == "open":
        raise ValueError(f"Experiment {experiment_id!r} has no conclusion yet")
    outcome["created_at"] = created.replace(tzinfo=UTC).isoformat()
    outcome["finished_at"] = finished.replace(tzinfo=UTC).isoformat() if finished else None
    return {
        "project_name": store.project_name,
        # Its runs can use several configs, so the experiment is its own group.
        "template": experiment_id,
        "task": "experiment",
        "run_id": outcome_id(store, experiment_id),
        "experiment_id": experiment_id,
        "hypothesis": outcome["hypothesis"],
        "agent": outcome["agent"],
        "experiment": _without_credentials(outcome),
        "status": "completed",
        "log_to_leaderboard": False,
        "headline": None,
        "metrics": {},
        "selected_point": None,
    }


def evidence_selectors(finding: dict) -> dict:
    """Discard submitted measurements, including any supplied without a selector."""
    evidence = finding.get("evidence", {})
    selectors = {k: evidence[k] for k in ("metric", "tables") if k in evidence}
    return {**finding, "evidence": selectors}

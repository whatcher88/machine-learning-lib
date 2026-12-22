"""Additive ranking records in the project result store.

Call these hooks inside the parent's results._database.connection(write=True)
transaction, alongside the corresponding run write. Never hold it during a fit.
"""

from collections.abc import Sequence
from dataclasses import asdict, replace

from ..results._tables import canonical, digest
from ..types import TaskResult
from .policy import Reference
from .verification import exclusion, finite

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ranking_boards (
    name VARCHAR, version BIGINT, comparability_key VARCHAR UNIQUE NOT NULL,
    definition JSON NOT NULL, baseline_run_id VARCHAR, PRIMARY KEY(name, version)
);
CREATE TABLE IF NOT EXISTS ranking_attempts (
    run_id VARCHAR PRIMARY KEY, request_id VARCHAR NOT NULL, attempt INTEGER NOT NULL,
    retry_of VARCHAR UNIQUE, plan_digest VARCHAR NOT NULL, comparability_key VARCHAR NOT NULL,
    agent VARCHAR NOT NULL, template VARCHAR NOT NULL, task VARCHAR NOT NULL, fold_plan VARCHAR,
    enabled BOOLEAN NOT NULL, started_at TIMESTAMPTZ DEFAULT current_timestamp,
    status VARCHAR NOT NULL, reason VARCHAR, seconds DOUBLE, cost DOUBLE,
    summary JSON, scores DOUBLE[], receipt VARCHAR, UNIQUE(request_id, attempt)
);
"""


# A scoped import can deliver a completed retry without its failed parents.
# The attempt number still counts those fits against the original agent's budget.
_SPEND = """
    SELECT agent, sum(attempts) AS attempts, sum(cost) AS cost FROM (
        SELECT agent, request_id, max(attempt) AS attempts, sum(cost) AS cost
        FROM ranking_attempts WHERE comparability_key=? AND enabled GROUP BY agent, request_id
    ) GROUP BY agent
"""


def _existing(db, request_id, plan_hash, agent, retry_of):
    rows = db.execute(
        """
        SELECT run_id, status, plan_digest, agent, retry_of FROM ranking_attempts
        WHERE request_id=? ORDER BY attempt DESC
    """,
        [request_id],
    ).fetchall()
    if not rows:
        if retry_of is not None:
            raise ValueError("Unknown retry request")
        return None, 1
    latest, status, previous, owner, _ = rows[0]
    if previous != plan_hash or owner != agent:
        raise ValueError("Conflicting request body or competitor")
    if retry_of is None:
        return latest, len(rows)
    for run_id, _, _, _, parent in rows:
        if parent == retry_of:
            return run_id, len(rows)
    if latest != retry_of or status != "failed":
        raise ValueError("Can only retry a failed attempt of this request")
    return None, len(rows) + 1


def _has_boards(db):
    return (
        db.execute("""
        SELECT 1 FROM information_schema.tables
        WHERE table_catalog=current_database() AND table_schema='main' AND table_name='ranking_boards'
    """).fetchone()
        is not None
    )


def _check(db, reference, plan, agent, retry_of):
    request_id = plan["request_id"]
    if not all(isinstance(key, str) and key.strip() for key in (agent, request_id)):
        raise ValueError("Expected a competitor and request ID")
    enabled = reference.enabled_for(plan)
    spec = reference.spec
    if enabled and spec.budget.backend not in ("any", plan["backend"]):
        raise ValueError("Backend exceeds leaderboard budget")
    if (
        db is not None
        and db.execute("SELECT project_name FROM store_info").fetchone()[0]
        != reference.project_name
    ):
        raise ValueError("Wrong project store")
    if db is None or not _has_boards(db):
        if retry_of is not None:
            raise ValueError("Unknown retry request")
        return None, 1
    key = reference.comparability_key
    identity = [spec.name, spec.version]
    board = db.execute(
        "SELECT comparability_key FROM ranking_boards WHERE name=? AND version=?", identity
    ).fetchone()
    if board and board[0] != key:
        raise ValueError("Frozen reference changed. Use a new leaderboard version")
    plan_hash = digest([key, plan])
    existing, attempt = _existing(db, request_id, plan_hash, agent, retry_of)
    if existing is not None:
        return existing, attempt
    if enabled and spec.budget.runs_per_agent is not None:
        used = db.execute(
            f"SELECT coalesce(sum(attempts), 0) FROM ({_SPEND}) WHERE agent=?",
            [key, agent],
        ).fetchone()[0]
        if used >= spec.budget.runs_per_agent:
            raise ValueError("Leaderboard attempt budget exhausted")
    return None, attempt


def check_budget(
    db, reference: Reference, plan: dict, *, agent: str, retry_of: str | None = None
) -> str | None:
    """Preview without writing. Use db=None before the project store exists.

    Return a replay ID or None for a new request. Only reserve grants the slot.
    """
    return _check(db, reference, plan, agent, retry_of)[0]


def reserve(
    db, reference: Reference, plan: dict, *, agent: str, run_id: str, retry_of: str | None = None
) -> tuple[str, bool]:
    """Atomically reserve a proposed run ID, or reconnect to an existing attempt.

    agent is the registered competitor across workers. Explicitly name the failed
    run to charge one new attempt. Replaying either submission is idempotent.
    """
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Expected a run ID")
    db.execute(_SCHEMA)
    existing, attempt = _check(db, reference, plan, agent, retry_of)
    if existing is not None:
        return existing, False
    if db.execute("SELECT 1 FROM ranking_attempts WHERE run_id=?", [run_id]).fetchone():
        raise ValueError("Run ID already reserved")
    _insert_attempt(db, reference, plan, run_id, agent, attempt, retry_of)
    return run_id, True


def _insert_attempt(db, reference, plan, run_id, agent, attempt, retry_of, started_at=None):
    if type(attempt) is not int or attempt < 1 or (attempt == 1) != (retry_of is None):
        raise ValueError("Invalid attempt history")
    enabled = reference.enabled_for(plan)
    request_id = plan["request_id"]
    key = reference.comparability_key
    spec = reference.spec
    plan_hash = digest([key, plan])
    db.execute(
        "INSERT INTO ranking_boards VALUES (?, ?, ?, ?, NULL) ON CONFLICT DO NOTHING",
        [spec.name, spec.version, key, reference.model_dump_json()],
    )
    db.execute(
        """
        INSERT INTO ranking_attempts (
            run_id, request_id, attempt, retry_of, plan_digest, comparability_key,
            agent, template, task, fold_plan, enabled, started_at, status, reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, coalesce(?::TIMESTAMPTZ, current_timestamp), 'running', ?)
    """,
        [
            run_id,
            request_id,
            attempt,
            retry_of,
            plan_hash,
            key,
            agent,
            plan["model_name"],
            plan["task"],
            plan["fingerprints"].get("membership"),
            enabled,
            started_at,
            "running" if enabled else "opted_out",
        ],
    )


def _reservation(db, run_id, seconds, cost):
    if any(v is not None and (not finite(v) or v < 0) for v in (seconds, cost)):
        raise ValueError("Expected finite nonnegative duration and cost")
    row = db.execute(
        """
        SELECT enabled, plan_digest, receipt, coalesce(seconds, epoch(current_timestamp - started_at))
        FROM ranking_attempts WHERE run_id=?
    """,
        [run_id],
    ).fetchone()
    if not row:
        raise ValueError("Unreserved run ID")
    enabled, plan_hash, receipt, elapsed = row
    return enabled, plan_hash, receipt, seconds if seconds is not None else max(0, elapsed)


def _finish(
    db, run_id, previous, receipt, status, reason, elapsed, cost, summary=None, scores=None
):
    if previous:
        if receipt != previous:
            raise ValueError("Conflicting finalized ranking record")
        return
    db.execute(
        """
        UPDATE ranking_attempts SET status=?, reason=?, seconds=?, cost=?,
            summary=?, scores=?, receipt=? WHERE run_id=?
    """,
        [status, reason, elapsed, cost, summary, scores, receipt, run_id],
    )


def fail(db, run_id: str, *, seconds: float | None = None, cost: float | None = None) -> None:
    """A failed fit still spends its slot. The shared run record owns the error."""
    enabled, _, receipt, elapsed = _reservation(db, run_id, seconds, cost)
    _finish(
        db,
        run_id,
        receipt,
        digest(["failed", seconds, cost]),
        "failed",
        "failed" if enabled else "opted_out",
        elapsed,
        cost,
    )


def persist(
    db,
    reference: Reference,
    plan: dict,
    run_id: str,
    result: TaskResult,
    *,
    scoring_fingerprints: Sequence[str] = (),
    seconds: float | None = None,
    cost: float | None = None,
) -> TaskResult:
    """Seal one measured summary and return the result to save in the shared store.

    Only the local worker supplies scoring evidence and resource use. With no
    reported duration the store clock measures the time since reservation.
    """
    enabled, plan_hash, previous, elapsed = _reservation(db, run_id, seconds, cost)
    key = reference.comparability_key
    if plan_hash != digest([key, plan]):
        raise ValueError("Reservation and execution plan differ")
    limit = reference.spec.budget.seconds_per_run
    if not enabled:
        reason = "opted_out"
    elif limit is not None and elapsed > limit:
        reason = "over_budget"
    else:
        reason = exclusion(reference, plan, result, scoring_fingerprints=scoring_fingerprints)
    headline = result.headline
    scores = None
    if reason is None:
        # DuckDB orders lists lexicographically. Negate only maximization axes.
        scores = [
            result.metrics[f"test/{name}"] * (1 if direction == "min" else -1)
            for name, direction in reference.decisions
        ]
    if headline:
        headline = replace(headline, comparability_key=key if reason is None else None)
        result = replace(result, headline=headline)
    train_rows = []
    folds = result.tables.get("folds")
    if folds is not None and "train_rows" in folds:
        if "point_id" in folds:
            folds = folds.loc[folds.point_id == result.selected_point]
        train_rows = [int(v) for v in folds["train_rows"] if finite(v)]
    elif plan["task"] == "train":
        train_rows = [len(plan["partitions"]["partitions"]["train"])]
    safe_headline = asdict(headline) if headline else None
    if safe_headline:
        for field in ("value", "std"):
            if not finite(safe_headline[field]):
                safe_headline[field] = None
    summary = canonical(
        {
            "selected_point": result.selected_point,
            "train_rows": train_rows,
            "metrics": {k: v if finite(v) else None for k, v in result.metrics.items()},
            "headline": safe_headline,
        }
    )
    receipt = digest(["completed", reason, summary, scoring_fingerprints, seconds, cost])
    _finish(db, run_id, previous, receipt, "completed", reason, elapsed, cost, summary, scores)
    if reason is None and reference.is_baseline(plan):
        db.execute(
            """
            UPDATE ranking_boards SET baseline_run_id=?
            WHERE comparability_key=? AND baseline_run_id IS NULL
        """,
            [run_id, key],
        )
    return result


def import_attempt(db, reference, plan, run_id, result, started_at):
    """Replay a trusted completed receipt without reserving a new fit or budget slot."""
    record = result.diagnostics["ranking"]
    db.execute(_SCHEMA)
    _insert_attempt(
        db,
        reference,
        plan,
        run_id,
        plan["agent"],
        record["attempt"],
        record["retry_of"],
        started_at,
    )
    stored = db.execute(
        "SELECT comparability_key FROM ranking_boards WHERE name=? AND version=?",
        [reference.spec.name, reference.spec.version],
    ).fetchone()
    if stored != (reference.comparability_key,):
        raise ValueError("Imported leaderboard conflicts with the frozen reference")
    verified = persist(
        db,
        reference,
        plan,
        run_id,
        result,
        scoring_fingerprints=record["scoring_fingerprints"],
        seconds=record["seconds"],
        cost=result.diagnostics.get("cost"),
    )
    reason = db.execute("SELECT reason FROM ranking_attempts WHERE run_id=?", [run_id]).fetchone()[
        0
    ]
    if (
        verified.headline != result.headline
        or record["reason"] != reason
        or record["eligible"] != (reason is None)
    ):
        raise ValueError("Imported ranking evidence does not reproduce the stored decision")

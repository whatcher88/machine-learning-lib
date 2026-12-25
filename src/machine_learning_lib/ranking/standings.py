"""Read compact standings without loading any model or task table."""

import json
from dataclasses import dataclass

from .ledger import _SPEND, _has_boards
from .policy import Reference


@dataclass(frozen=True)
class Standings:
    name: str
    version: int
    comparability_key: str
    baseline_run_id: str | None
    decisions: tuple[tuple[str, str], ...]
    entries: list[dict]
    agents: list[dict]


def _board(db, name, version):
    row = None
    if _has_boards(db):
        row = db.execute(
            "SELECT definition, comparability_key, baseline_run_id FROM ranking_boards "
            "WHERE name=? AND version=?",
            [name, version],
        ).fetchone()
    if not row:
        raise KeyError(f"Unknown leaderboard {name!r} version {version}")
    definition, key, baseline = row
    reference = Reference.model_validate_json(definition)
    if reference.comparability_key != key:
        raise ValueError("Stored leaderboard definition and comparison key differ")
    return reference, baseline


def load_reference(db, name: str, version: int) -> Reference:
    """Recover the pinned recipe and policy identities for a resumed attempt."""
    return _board(db, name, version)[0]


def _records(db, query, parameters):
    cursor = db.execute(query, parameters)
    columns = [c[0] for c in cursor.description]
    result = []
    for values in cursor.fetchall():
        row = dict(zip(columns, values, strict=True))
        if summary := row.pop("summary"):
            row.update(json.loads(summary))
        else:
            row.update(headline=None, metrics={}, selected_point=None, train_rows=[])
        result.append(row)
    return result


def standings(
    db,
    name: str,
    version: int,
    *,
    task: str | None = None,
    fold_plan: str | None = None,
    confirmations: dict[str, str] | None = None,
) -> Standings:
    """Filter candidate scores, keeping attempt spend across the entire version."""
    reference, baseline = _board(db, name, version)
    key = reference.comparability_key
    # Run IDs stabilize display order only. Equal decision vectors share a rank.
    # A run of an abandoned experiment keeps its record and its cost, and loses its place.
    candidates = """
        SELECT * EXCLUDE (reason, scores),
            coalesce(reason, CASE WHEN abandoned THEN 'abandoned' END) AS reason,
            CASE WHEN NOT abandoned THEN scores END AS scores
        FROM (
            SELECT *, run_id IN (
                SELECT run_id FROM runs JOIN experiments USING (experiment_id)
                WHERE experiments.status='abandoned'
            ) AS abandoned
            FROM ranking_attempts WHERE comparability_key=?
                AND (? IS NULL OR task=?) AND (? IS NULL OR fold_plan=?)
        )
    """
    params = [key, task, task, fold_plan, fold_plan]
    if confirmations is not None:
        candidates = f"""
            SELECT * EXCLUDE (reason, scores, confirmation),
                coalesce(reason, CASE WHEN confirmation != 'confirmed'
                    THEN 'tracking_' || confirmation END) AS reason,
                CASE WHEN confirmation='confirmed' THEN scores END AS scores
            FROM (
                SELECT *, coalesce(map(?::VARCHAR[], ?::VARCHAR[])[run_id], 'pending') AS confirmation
                FROM ({candidates}) AS local_scores
            )
        """
        params = [list(confirmations), list(confirmations.values()), *params]
    entries = _records(
        db,
        f"""
        WITH candidates AS ({candidates})
        SELECT run_id, request_id, attempt, retry_of, agent, template, task, fold_plan,
            enabled AS log_to_leaderboard, status, reason, reason IS NULL AS eligible, seconds, cost, summary,
            CASE WHEN reason IS NULL THEN rank() OVER (ORDER BY scores NULLS LAST) END AS rank
        FROM candidates ORDER BY rank NULLS LAST, run_id
    """,
        params,
    )
    agents = _records(
        db,
        f"""
        WITH candidates AS ({candidates}), best AS (
            SELECT * FROM candidates WHERE enabled
            QUALIFY row_number() OVER (PARTITION BY agent ORDER BY scores NULLS LAST, run_id)=1
        ), spend AS ({_SPEND})
        SELECT agent, attempts, spend.cost,
            CASE WHEN reason IS NULL THEN run_id END AS run_id,
            CASE WHEN reason IS NULL THEN template END AS template,
            CASE WHEN reason IS NULL THEN task END AS task,
            CASE WHEN reason IS NULL THEN summary END AS summary,
            CASE WHEN reason IS NULL THEN rank() OVER (ORDER BY scores NULLS LAST) END AS rank
        FROM best JOIN spend USING (agent) ORDER BY rank NULLS LAST, agent
    """,
        [*params, key],
    )
    return Standings(name, version, key, baseline, reference.decisions, entries, agents)

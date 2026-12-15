"""Run and ranking records share one writer transaction per state change."""

import json
from dataclasses import asdict

from .. import ranking


def reference(plan):
    return ranking.Reference.model_validate_json(json.dumps(plan["ranking_reference"]))


def preview(store, plan):
    if "ranking_reference" not in plan:
        return
    board = reference(plan)
    if store.path.is_file():
        with store._connection() as db:
            ranking.check_budget(db, board, plan, agent=plan["agent"])
    else:
        ranking.check_budget(None, board, plan, agent=plan["agent"])


def reserve_attempt(db, plan, run_id, retry_of):
    attempt = ranking.reserve(
        db, reference(plan), plan, agent=plan["agent"], run_id=run_id, retry_of=retry_of
    )
    if attempt != (run_id, True):
        raise ValueError("Ranking reservation disagrees with the result store")


def seal_attempt(db, plan, run_id, result, summary, fingerprints):
    checked = ranking.persist(
        db,
        reference(plan),
        plan,
        run_id,
        result,
        scoring_fingerprints=fingerprints,
        cost=result.diagnostics.get("cost"),
    )
    reason, attempt, retry_of, seconds = db.execute(
        "SELECT reason, attempt, retry_of, seconds FROM ranking_attempts WHERE run_id=?", [run_id]
    ).fetchone()
    if checked.headline:
        summary["headline"] = asdict(checked.headline)
    summary["diagnostics"]["ranking"] = {
        "seconds": seconds,
        "scoring_fingerprints": list(fingerprints),
        "eligible": reason is None,
        "reason": reason,
        "attempt": attempt,
        "retry_of": retry_of,
    }

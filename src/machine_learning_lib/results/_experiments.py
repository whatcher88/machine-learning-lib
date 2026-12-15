"""Project experiment definitions, transactional admission and attributed outcomes."""

import re
from contextlib import nullcontext
from hashlib import sha256

_LIMITS = ("max_runs", "max_seconds", "max_test_runs")
_DEFINITION = ("name", "hypothesis", "agent", "baseline_run_id", *_LIMITS)


def default_id(request_id: str) -> str:
    # Also used by the v3 migration. Requests are unique within one project.
    return "exp-" + sha256(request_id.encode()).hexdigest()[:32]


def _text(key, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty {key}")


def _rows(cursor):
    keys = [field[0] for field in cursor.description]
    return [dict(zip(keys, row)) for row in cursor.fetchall()]


def _definition(db, request, plan):
    key = plan.get("experiment_id", default_id(request.request_id))
    if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]*", key):
        raise ValueError("Expected a valid experiment ID")
    previous = None
    if db is not None:
        rows = _rows(
            db.execute(
                "SELECT * EXCLUDE (created_at, finished_at) FROM experiments WHERE experiment_id=?",
                [key],
            )
        )
        previous = rows[0] if rows else None
    name = (
        plan.get("experiment_label")
        or plan.get("experiment_id")
        or f"{request.task} {request.model_name}"
    )
    definition = {
        "name": name,
        "hypothesis": name,
        "agent": plan.get("agent", "local"),
        "baseline_run_id": None,
        **dict.fromkeys(_LIMITS),
    }
    if previous:
        definition.update({k: previous[k] for k in _DEFINITION})
    # The pinned definition travels with each plan, even on a single-run import.
    supplied = dict(plan.get("experiment", {}))
    for field in ("hypothesis", "baseline_run_id", *_LIMITS):
        if field in plan:
            supplied[field] = plan[field]
    for field, value in supplied.items():
        # Two previews can precede the first reservation. Its writer owns the
        # experiment, while each plan still identifies the agent doing that run.
        if previous and field == "agent":
            continue
        if field not in definition or (previous and previous[field] != value):
            raise ValueError(f"Conflicting experiment {field} for {key!r}")
        definition[field] = value
    for field in ("name", "hypothesis", "agent"):
        _text(field, definition[field])
    if definition["baseline_run_id"] is not None:
        _text("baseline_run_id", definition["baseline_run_id"])
    for field in _LIMITS:
        value = definition[field]
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"Expected positive {field}")
        if value is not None and request.backend != "local":
            raise ValueError("Experiment budgets require local execution in a shared store")
    return key, definition, previous


def uses_test(request):
    return request.task != "adversarial_validation" and request.options.score_on == "test"


# Count retries already spent even if only the final attempt was imported. A failed
# test-scoring request also consumes a slot since it may already have read test data.
_USAGE = """
    SELECT experiment_id, sum(attempts)::BIGINT AS attempts,
           sum(IF(uses_test, attempts, 0))::BIGINT AS test_attempts
    FROM (
        SELECT experiment_id, request_id, max(attempt) AS attempts,
               bool_or(uses_test) AS uses_test
        FROM runs GROUP BY experiment_id, request_id
    ) GROUP BY experiment_id
"""


def _check(db, request, key, definition, previous):
    baseline = definition["baseline_run_id"]
    if (
        baseline
        and not previous
        and (
            db is None
            or not db.execute(
                "SELECT 1 FROM runs WHERE run_id=? AND status='completed'", [baseline]
            ).fetchone()
        )
    ):
        raise ValueError("Expected a completed baseline run in this project")
    if not previous:
        return
    if previous["status"] != "open":
        raise ValueError(f"Experiment {key!r} is closed")
    if not any(definition[k] for k in _LIMITS):
        return
    attempts, tests, elapsed = db.execute(
        f"""SELECT attempts, test_attempts, epoch(current_timestamp - created_at)
            FROM experiments JOIN ({_USAGE}) USING (experiment_id) WHERE experiment_id=?""",
        [key],
    ).fetchone()
    for field, used in zip(_LIMITS, (attempts, elapsed, tests if uses_test(request) else 0)):
        if definition[field] and used >= definition[field]:
            raise ValueError(f"Experiment {key!r} budget exhausted ({field})")


def bind(store, request, plan, options):
    """Resolve without writing. Reservation rechecks inside the writer lock."""
    with store._connection() if store.path.is_file() else nullcontext(None) as db:
        key, definition, previous = _definition(db, request, {**plan, **options})
        prior = (
            previous
            and db.execute(
                "SELECT json_extract_string(plan, '$.experiment.agent') FROM runs "
                "WHERE request_id=? AND experiment_id=? LIMIT 1",
                [request.request_id, key],
            ).fetchone()
        )
        if prior:
            # Keep the originally previewed definition for an idempotent replay.
            definition["agent"] = prior[0] or definition["agent"]
        else:
            _check(db, request, key, definition, previous)
    plan.update(experiment_id=key, experiment=definition)


def attach(db, request, plan, *, importing):
    key, definition, previous = _definition(db, request, plan)
    # Remote workers have no local copy of the submitter's baseline.
    if not importing and request.backend == "local":
        _check(db, request, key, definition, previous)
    if not previous:
        db.execute(
            """INSERT INTO experiments
                (experiment_id, name, hypothesis, agent, baseline_run_id,
                 max_runs, max_seconds, max_test_runs) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [key, *(definition[k] for k in _DEFINITION)],
        )
    return key


def summaries(store, *, experiment_id=None, status=None, limit=50):
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("Expected a limit between 1 and 1000")
    if not store.path.is_file():
        return []
    with store._connection() as db:
        return _rows(
            db.execute(
                f"""
            WITH counts AS (
                SELECT experiment_id, count(*) AS run_count,
                       count(*) FILTER (status='running') AS running_runs,
                       count(*) FILTER (status='completed') AS completed_runs,
                       count(*) FILTER (status='failed') AS failed_runs
                FROM runs GROUP BY experiment_id
            )
            SELECT * REPLACE (created_at::VARCHAR AS created_at, finished_at::VARCHAR AS finished_at)
            FROM experiments JOIN counts USING (experiment_id)
                JOIN ({_USAGE}) USING (experiment_id)
            WHERE (? IS NULL OR experiment_id=?) AND (? IS NULL OR status=?)
            ORDER BY created_at DESC, experiment_id LIMIT ?
            """,
                [experiment_id, experiment_id, status, status, limit],
            )
        )


def finish(store, key, *, status, conclusion, best_run_id, next_experiment):
    if status not in {"completed", "abandoned"}:
        raise ValueError("Expected completed or abandoned")
    _text("conclusion", conclusion)
    if next_experiment is not None:
        _text("next_experiment", next_experiment)
    with store._connection(write=True) as db:
        row = db.execute(
            "SELECT status, conclusion, best_run_id, next_experiment FROM experiments "
            "WHERE experiment_id=?",
            [key],
        ).fetchone()
        if not row:
            raise KeyError(f"Unknown experiment {key!r}")
        outcome = (status, conclusion, best_run_id, next_experiment)
        if row == outcome:
            return
        if row[0] != "open":
            raise ValueError(f"Experiment {key!r} is closed")
        if db.execute(
            "SELECT 1 FROM runs WHERE experiment_id=? AND status='running'", [key]
        ).fetchone():
            raise ValueError("Experiment still has running attempts")
        if (
            best_run_id is not None
            and not db.execute(
                "SELECT 1 FROM runs WHERE experiment_id=? AND run_id=? AND status='completed'",
                [key, best_run_id],
            ).fetchone()
        ):
            raise ValueError("The best run must be a completed member of this experiment")
        db.execute(
            """UPDATE experiments SET status=?, conclusion=?, best_run_id=?, next_experiment=?,
                       finished_at=current_timestamp WHERE experiment_id=?""",
            [*outcome, key],
        )

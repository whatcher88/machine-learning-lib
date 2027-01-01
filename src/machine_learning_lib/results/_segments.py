"""The scores by segment of the runs of a leaderboard, to read those of many runs at once.

The table is an addition beside the finished runs, outside the store version. Call save inside
the results._database.connection(write=True) transaction.
"""

import logging
import math
from collections.abc import Sequence

import pandas as pd

from ..evaluation import segment_definition
from ..types import TaskResult

_log = logging.getLogger(__name__)

# No run table can have this name, because both would be in the main schema.
TABLE = "segment_scores"
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    run_id VARCHAR NOT NULL, definition VARCHAR NOT NULL, segment VARCHAR, rows BIGINT NOT NULL,
    actual DOUBLE, predicted DOUBLE, metric VARCHAR NOT NULL, value DOUBLE,
    status VARCHAR NOT NULL, reason VARCHAR, created_at TIMESTAMPTZ DEFAULT current_timestamp
);
"""
_COLUMNS = (
    "run_id", "definition", "segment", "rows", "actual", "predicted", "metric", "value",
    "status", "reason", "created_at",
)
_NEEDED = {
    "definition_digest", "dimension", "label", "rows", "actual", "predicted", "metric", "value",
    "status", "reason",
}


def _number(value) -> float | None:
    return None if pd.isna(value) or not math.isfinite(value) else float(value)


def _records(table: pd.DataFrame) -> tuple[str, list[list]]:
    """The definition of a segments table and its rows, without the run ID."""
    if missing := _NEEDED - set(table):
        raise ValueError(f"The segments table lacks {sorted(missing)}")
    if table["definition_digest"].nunique(dropna=False) != 1:
        raise ValueError("Expected a segments table with one definition")
    # The report has no column for them, so their rows could not be told apart.
    for name in ("split", "point_id"):
        if name in table and table[name].nunique(dropna=False) > 1:
            raise ValueError(f"The segments table has rows of more than one {name}")
    if table.duplicated(["dimension", "label", "metric"]).any():
        raise ValueError("The segments table repeats a segment and metric")
    definition = table["definition_digest"].iloc[0]
    rows = [
        [
            definition,
            None if row.dimension == "all" else row.label,
            int(row.rows),
            _number(row.actual),
            _number(row.predicted),
            row.metric,
            _number(row.value),
            row.status,
            None if pd.isna(row.reason) else row.reason,
        ]
        for row in table.itertuples()
    ]
    return definition, rows


def _table_type(db) -> str | None:
    row = db.execute(
        """
        SELECT table_type FROM information_schema.tables
        WHERE table_catalog=current_database() AND table_schema='main' AND lower(table_name)=?
    """,
        [TABLE],
    ).fetchone()
    return row and row[0]


def _check_name(db) -> None:
    if _table_type(db) not in (None, "BASE TABLE"):
        raise ValueError(f"A run table of an older library has the name {TABLE}")


def _write(db, run_id: str, definition: str, rows: list[list]) -> None:
    db.execute(_SCHEMA)
    db.execute(f"DELETE FROM {TABLE} WHERE run_id=? AND definition=?", [run_id, definition])
    db.executemany(
        f"INSERT INTO {TABLE} ({', '.join(_COLUMNS[:-1])}) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [[run_id, *row] for row in rows],
    )


def save(db, run_id: str, table: pd.DataFrame) -> None:
    """Replace the rows of this run and of the definition of the table."""
    definition, rows = _records(table)
    _check_name(db)
    _write(db, run_id, definition, rows)


def save_run(db, run_id: str, plan: dict, result: TaskResult) -> None:
    """Save the report of a new run, if it has one of the segments of its leaderboard.

    A run of the old shape can have a table of the same name, so the plan says which it is.
    A report that is refused does not cost the run. An error of the database still does,
    because it leaves nothing of the transaction.
    """
    segments = (plan.get("board") or {}).get("segments")
    table = result.tables.get("segments")
    if not segments or table is None:
        return
    try:
        definition, rows = _records(table)
        if definition != segment_definition(segments):
            raise ValueError("The segments table is not of the segments of the leaderboard")
        _check_name(db)
    except (ValueError, TypeError) as exc:
        _log.warning("The scores by segment of run %s were not saved: %s", run_id, exc)
        return
    _write(db, run_id, definition, rows)


def read(db, run_ids: Sequence[str], definition: str) -> pd.DataFrame:
    """The reports of the runs under one definition. db is None when there is no store yet."""
    rows = []
    if db is not None and _table_type(db) == "BASE TABLE":
        names = ", ".join(_COLUMNS[:-1])
        rows = db.execute(
            f"SELECT {names}, created_at::VARCHAR FROM {TABLE} "
            "WHERE definition=? AND list_contains(?::VARCHAR[], run_id) "
            "ORDER BY run_id, segment NULLS FIRST, metric",
            [definition, list(run_ids)],
        ).fetchall()
    # Objects keep None where a number is absent, rather than NaN.
    return pd.DataFrame(rows, columns=list(_COLUMNS), dtype=object)


def reports(db, run_id: str | None = None) -> list[tuple[str, str]]:
    """The run and the definition of every report, or of those of one run."""
    if _table_type(db) != "BASE TABLE":
        return []
    return db.execute(
        f"SELECT DISTINCT run_id, definition FROM {TABLE} "
        "WHERE ?::VARCHAR IS NULL OR run_id=? ORDER BY run_id, definition",
        [run_id, run_id],
    ).fetchall()


def by_run(report: pd.DataFrame) -> dict[str, dict]:
    """The scores of each run of a report of read.

    They are the rows that count, under all, and those of each segment, under segments.
    """
    runs = {}
    for row in report.itertuples():
        part = runs.setdefault(row.run_id, {}).setdefault(
            row.segment,
            {"rows": row.rows, "actual": row.actual, "predicted": row.predicted, "metrics": {}},
        )
        part["metrics"][row.metric] = row.value
    # The rows that count are the part without a segment.
    return {run_id: {"all": parts.pop(None), "segments": parts} for run_id, parts in runs.items()}

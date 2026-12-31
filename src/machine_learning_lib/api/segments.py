"""Show a leaderboard by segment, and score the saved predictions of runs for it.

Nothing trains and no run changes. Only reports by segment are added beside the runs. The
package of a project is never imported, because the command line may not be able to.
"""

import json
import logging
import math
import warnings
from collections.abc import Sequence
from dataclasses import replace

import duckdb
import pandas as pd
from pydantic import TypeAdapter

from ..backends.planning import board_spec
from ..config import Project
from ..config._board import _rows_file
from ..evaluation import (
    board_rows,
    saved_predictions,
    score_entry,
    segment_columns,
    segment_definition,
)
from ..evaluation._operating_point import SELECT
from ..evaluation.definitions import bind, definitions_for
from ..evaluation.entry import segment_reason
from ..ranking import load_reference
from ..ranking.rules import within_tie
from ..registry import Registry, RegistryError
from ..results import ResultStore
from ..tasks.aggregation import summarize_segments
from ..types import BoardSpec, ComponentSpec
from .experiments import leaderboard
from .locations import result_store
from .projects import _project


_log = logging.getLogger(__name__)


class _NotScored(Exception):
    """A reason why the saved predictions of one run cannot be scored."""


# What the files, the readers and the store raise on purpose. ValueError covers a wrong file
# of a leaderboard or of the registry, and a table that is refused or corrupt. ImportError
# says that the client of S3 is not installed.
_EXPECTED = (_NotScored, ValueError, OSError, ImportError, duckdb.Error)


def _reason(exc: Exception) -> str:
    if isinstance(exc, _EXPECTED):
        return segment_reason(exc) or type(exc).__name__
    # Probably a mistake in the code, so say what it is and keep where it happened.
    _log.error("The saved predictions could not be scored", exc_info=exc)
    return f"{type(exc).__name__}: {exc}"


def _stored(read, *args):
    """Read a run or a table of it. Its KeyError says that there is none of that name."""
    try:
        return read(*args)
    except KeyError as exc:
        raise _NotScored(exc.args[0]) from exc


def ensure_reports(
    handle: Project, store: ResultStore, name: str | None, run_ids: Sequence[str]
) -> dict[str, str]:
    """Save a report by segment of every run that has none for the segments of the file.

    name is a shared leaderboard, or None for the one of the folder. Return, for each run
    that could not be scored, the reason.
    """
    waiting = list(dict.fromkeys(run_ids))
    try:
        own = handle.board_name()
        if name and own and name != own:
            raise _NotScored(f"The leaderboard of this folder is {own}, not {name}")
        name = name or own
        blocks = handle.blocks(name)
        if blocks is None:
            raise _NotScored("There is no leaderboard file with a metrics block")
        segments = tuple(blocks.segments.items())
        if not segments:
            return {}
        if not store.path.is_file():
            return {run_id: f"Unknown run {run_id!r}" for run_id in waiting}
        done = set(store.segment_scores(waiting, segment_definition(segments))["run_id"])
        waiting = [run_id for run_id in waiting if run_id not in done]
    except Exception as exc:  # Nothing is raised from here: it is the reason of every run.
        return dict.fromkeys(waiting, _reason(exc))

    boards, reasons = {}, {}
    for run_id in waiting:
        try:
            plan = _stored(store.get_plan, run_id)
            boards[run_id] = _board_of(plan, blocks.name, blocks.version, segments)
        except Exception as exc:  # The other runs are still scored.
            reasons[run_id] = _reason(exc)
    if not boards:
        return reasons
    try:
        source = blocks.dataset.source.uri
        uri = str(_rows_file(handle.root, handle.board_path(name), source, None))
    except Exception as exc:
        return reasons | dict.fromkeys(boards, _reason(exc))

    registry, read = Registry(), {}
    for run_id, board in boards.items():
        try:
            run = _stored(store.get_run, run_id)
            table = _score_run(run, replace(board, uri=uri), registry, read)
            _check_rows(table, run.metrics, board.metrics)
            store.save_segment_scores(run_id, table)
        except Exception as exc:
            reasons[run_id] = _reason(exc)
    return reasons


def _board_of(plan: dict, name: str, version: int, segments: tuple) -> BoardSpec:
    """The leaderboard of the plan of a run, with the segments of today."""
    if not plan.get("board"):
        raise _NotScored("the run has no leaderboard with a metrics block in its plan")
    # As restore_request reads it, without the components that only the project can import.
    board = TypeAdapter(BoardSpec).validate_json(json.dumps(plan["board"]), strict=True)
    if (board.name, board.version) != (name, version):
        raise _NotScored(
            f"the run is of {board.name} version {board.version} "
            f"and the file is {name} version {version}"
        )
    if plan["options"]["score_on"] != "test":
        raise _NotScored("the run was scored on the validation rows, not on the test rows")
    return replace(board, segments=segments)


def _check_rows(table: pd.DataFrame, saved: dict, metrics: tuple[str, ...]) -> None:
    """The rows that count give the metrics of the run, unless the rows file has changed."""
    reference = table[table["is_reference"]]
    # A mean of only some folds is not a metric of a run, so it counts as undefined.
    found = {row.metric: float(row.value) for row in reference.itertuples() if row.status == "ok"}
    for metric in metrics:
        new, old = found.get(metric), saved.get(f"test/{metric}")
        if new is None and old is None:
            continue
        if new is None or old is None or not math.isclose(new, old, rel_tol=1e-9, abs_tol=1e-12):
            new, old = ("undefined" if value is None else value for value in (new, old))
            raise _NotScored(
                "the rows of the leaderboard changed since the run: "
                f"{metric} is {new} on them and the run has {old}"
            )


def _score_run(run, board: BoardSpec, registry: Registry, read: dict) -> pd.DataFrame:
    """The segments table of one run. read keeps the rows that are already read."""
    for metric in board.metrics:
        try:
            registry.lookup("evaluation", metric)
        except RegistryError as exc:
            raise _NotScored(
                f"{metric} is a metric of the project: its segments are scored in a run"
            ) from exc
    if "predictions" not in run.artifacts:
        raise _NotScored("the run saved no predictions")
    definitions = definitions_for(
        bind(ComponentSpec(metric), registry) for metric in board.metrics
    )
    selects = any("policy" in definition for definition in definitions.values())
    predictions = run.table("predictions")

    # What board_rows reads of a leaderboard. The file and the segments are those of today.
    wanted = (board.key, board.label, board.label_dtype, board.test, board.where)
    if wanted not in read:
        read[wanted] = board_rows(board, "test", columns=segment_columns(board))
    rows = read[wanted]

    def score(table, threshold=SELECT):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            report = score_entry(
                board,
                rows,
                saved_predictions(table, board),
                registry=registry,
                threshold=threshold,
            )
        # score_entry warns instead of raising when it cannot score the segments.
        if "segments" not in report.tables:
            raise _NotScored("; ".join(str(warning.message) for warning in caught))
        return report.tables["segments"]

    # A run with folds keeps the predictions of each one under a first level of the index.
    index = predictions.index
    if index.nlevels == len(board.key) + 1 and index.names[0] == "fold":
        if selects:
            raise _NotScored(
                "a run with folds and a threshold metric is scored by segment in a run"
            )
        numbers = index.get_level_values(0)
        return summarize_segments([
            score(predictions[numbers == number].droplevel(0)).assign(split="test", point_id="")
            for number in numbers.unique()
        ])
    if not selects:
        return score(predictions)
    threshold = _stored(run.table, "operating_points").at[0, "threshold"]
    return score(predictions, None if pd.isna(threshold) else float(threshold))


def segments(name=None, *, project=None, metric=None, entry=None) -> dict:
    """Show the ranked entries of a leaderboard by segment, or open the named ones.

    Without entry, give one metric of every ranked entry that measured it: the primary one,
    or metric. With entry, a list of run IDs or config names, give what each of those
    entries measured.
    Saved predictions that have no scores in the segments of the file are scored first.
    """
    if metric is not None and entry is not None:
        raise ValueError("Leave out metric or entry: an opened entry has every metric")
    handle = _project(project)
    name = name or handle.board_name()
    if not name:
        raise ValueError("Name a leaderboard, or add leaderboard.yaml to the folder of the model")
    board_spec(handle, name)  # Refuses a name that is not of a leaderboard here.
    board = handle.blocks(name)
    if board is None:
        raise ValueError("Segments are set in a leaderboard file with a metrics block")
    if not board.segments:
        raise ValueError(f"The leaderboard {name} has no segments. Add segments to its file")
    if metric is not None and metric not in board.names:
        raise ValueError(
            f"The leaderboard {name} does not list the metric {metric!r}. "
            f"It lists: {', '.join(board.names)}"
        )

    store = result_store(handle)
    try:
        with store._connection() as db:
            load_reference(db, name, board.version)
    except (FileNotFoundError, KeyError) as exc:
        # There is no results file, or nothing in it is of this version of the leaderboard.
        raise ValueError(
            f"No run of {name} version {board.version} yet. Run a config to get one"
        ) from exc
    body = leaderboard(name, project=handle)
    ranked = [row for row in body["entries"] if row["rank"] is not None]
    if entry is None:
        metric = metric or board.metrics.primary
        wanted = ranked
    else:
        names = [entry] if isinstance(entry, str) else entry
        found = [_ranked_entry(ranked, asked) for asked in names]
        # An entry that is named twice is opened once, where it was first named.
        wanted = list({row["run_id"]: row for row in found}.values())

    run_ids = [row["run_id"] for row in ranked]
    reasons = ensure_reports(handle, store, name, run_ids)
    definition = segment_definition(board.segments.items())
    report = store.segment_scores(run_ids, definition)
    reports = {}
    for found in report.itertuples():
        part = reports.setdefault(found.run_id, {}).setdefault(
            found.segment,
            {
                "rows": found.rows,
                "actual": found.actual,
                "predicted": found.predicted,
                "metrics": {},
            },
        )
        part["metrics"][found.metric] = found.value

    head = ("rank", "run_id", "name", "kind")
    scored, not_scored = [], []
    for row in wanted:
        parts = reports.get(row["run_id"])
        if parts is None:
            reason = reasons.get(row["run_id"], "not scored yet")
        elif metric and not any(metric in part["metrics"] for part in parts.values()):
            reason = f"the run did not measure {metric}"
        else:
            scored.append(row)
            continue
        not_scored.append({"run_id": row["run_id"], "name": row["name"], "reason": reason})
    top = {"leaderboard": board.name, "version": board.version, "definition": definition}
    top.update(segments=dict(board.segments), not_scored=not_scored)

    if entry is not None:
        entries = []
        for row in scored:
            parts = reports[row["run_id"]]
            for part in parts.values():
                measured = part["metrics"]
                part["metrics"] = {key: measured[key] for key in board.names if key in measured}
            entries.append({
                **{key: row[key] for key in head},
                "all": parts[None],
                "segments": {segment: parts[segment] for segment in board.segments},
            })
        return {**top, "metrics": list(board.names), "entries": entries}

    direction = store.metric_directions(run_ids).get(metric)
    entries = []
    for row in scored:
        cells = {
            segment: {
                "value": part["metrics"].get(metric),
                "rows": part["rows"],
                "best": False,
                "tied": False,
            }
            for segment, part in reports[row["run_id"]].items()
        }
        entries.append({
            **{key: row[key] for key in head},
            "all": cells[None],
            "segments": {segment: cells[segment] for segment in board.segments},
        })
    if direction:
        _mark([row["all"] for row in entries], direction, board.tie_within)
        for segment in board.segments:
            _mark([row["segments"][segment] for row in entries], direction, board.tie_within)
    return {**top, "metric": metric, "direction": direction, "entries": entries}


def _ranked_entry(ranked: list[dict], asked: str) -> dict:
    """The entry with this run ID, or the best ranked one of the config of this name."""
    for key in ("run_id", "name"):
        for row in ranked:
            if row[key] == asked:
                return row
    if not ranked:
        raise ValueError(f"No ranked entry is named {asked!r}. Run a config to get one")
    names = ", ".join(dict.fromkeys(row["name"] for row in ranked))
    raise ValueError(f"No ranked entry is named {asked!r}. The ranked entries are: {names}")


def _mark(cells: list[dict], direction: str, tie_within: float | None) -> None:
    """Mark the best value of a column, and the others that are tied with it."""
    values = [cell["value"] for cell in cells if cell["value"] is not None]
    if not values:
        return
    best = min(values) if direction == "min" else max(values)
    first = next(cell for cell in cells if cell["value"] == best)
    first["best"] = True
    for cell in cells:
        value = cell["value"]
        near = value is not None and within_tie(value, best, tie_within)
        cell["tied"] = cell is not first and near

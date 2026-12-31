"""Score the saved predictions of runs in the segments that their leaderboard has today.

Nothing trains and no run changes. Only reports by segment are added beside the runs. The
package of a project is never imported, because the command line may not be able to.
"""

import json
import warnings
from collections.abc import Sequence
from dataclasses import replace

import pandas as pd
from pydantic import TypeAdapter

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
from ..registry import Registry, RegistryError
from ..results import ResultStore
from ..tasks.aggregation import summarize_segments
from ..types import BoardSpec, ComponentSpec


class _NotScored(Exception):
    """A reason why the saved predictions of one run cannot be scored."""


def _reason(exc: Exception) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])  # str of a KeyError quotes its message.
    return segment_reason(exc) or type(exc).__name__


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
        if not waiting:
            return {}
        source = blocks.dataset.source.uri
        uri = str(_rows_file(handle.root, handle.board_path(name), source, None))
    except Exception as exc:
        return dict.fromkeys(waiting, _reason(exc))

    registry, read, reasons = Registry(), {}, {}
    for run_id in waiting:
        try:
            plan = store.get_plan(run_id)
            board = _board_of(plan, blocks.name, uri, segments)
            table = _score_run(store.get_run(run_id), board, registry, read)
            store.save_segment_scores(run_id, table)
        except Exception as exc:  # The other runs are still scored.
            reasons[run_id] = _reason(exc)
    return reasons


def _board_of(plan: dict, name: str, uri: str, segments: tuple) -> BoardSpec:
    """The leaderboard of the plan of a run, with the rows file and the segments of today."""
    if not plan.get("board"):
        raise _NotScored("the run has no leaderboard with a metrics block in its plan")
    # As restore_request reads it, without the components that only the project can import.
    board = TypeAdapter(BoardSpec).validate_json(json.dumps(plan["board"]), strict=True)
    if board.name != name:
        raise _NotScored(f"the run is of the leaderboard {board.name}, not {name}")
    if plan["options"]["score_on"] != "test":
        raise _NotScored("the run was scored on the validation rows, not on the test rows")
    return replace(board, uri=uri, segments=segments)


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
    threshold = run.table("operating_points").at[0, "threshold"]
    return score(predictions, None if pd.isna(threshold) else float(threshold))

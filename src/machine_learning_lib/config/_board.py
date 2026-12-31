"""Check the blocks of a leaderboard file against its rows and the registry of a project."""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from ..registry import Registry, RegistryError
from ..registry.catalog import GIVE_WAY
from ..types import BoardSpec
from ._yaml import ConfigError

if TYPE_CHECKING:
    from ..ranking import Board


def board_error(path: Path, block: str, value: object, reason: str) -> ConfigError:
    return ConfigError(f"{path}: {block} = {value!r}: {reason}")


def _metrics(board: "Board") -> tuple[tuple[str, str], ...]:
    """Every metric of a leaderboard after the block that lists it."""
    listed = board.metrics
    return (
        ("metrics.primary", listed.primary),
        *(("metrics.tie_break", name) for name in listed.tie_break),
        *(("metrics.auxiliary", name) for name in listed.auxiliary),
    )


def _check_metrics(registry: Registry, path: Path, board: "Board") -> None:
    """Every metric is a plain one, and those that rank have a better side."""
    for block, name in _metrics(board):
        try:
            entry = registry.lookup("evaluation", name)
        except RegistryError as exc:
            raise board_error(path, block, name, str(exc)) from exc
        if name in GIVE_WAY and not entry.path.startswith("machine_learning_lib."):
            reason = (
                f"This project defines its own {name} in {entry.path}, and a leaderboard "
                "measures every entry with the built-in one. Rename the metric of the "
                "project, or use another name in the leaderboard"
            )
            raise board_error(path, block, name, reason)
        if entry.kind != "metric" or entry.options["input"].startswith("context."):
            reason = "A leaderboard takes a plain metric that reads no context column"
            raise board_error(path, block, name, reason)
        if block != "metrics.auxiliary" and entry.options.get("direction") is None:
            reason = "This metric has no better side, so it cannot decide a ranking"
            raise board_error(path, block, name, reason)


def _check_answer(registry: Registry, path: Path, board: "Board", dtype: str) -> None:
    """A forecast is a number, so it cannot be compared with a true or false answer."""
    if dtype != "bool":
        return
    for block, name in _metrics(board):
        if registry.lookup("evaluation", name).options["input"] == "value":
            reason = (
                "This metric compares numbers, so dataset.label.dtype must be int or float, "
                "not bool"
            )
            raise board_error(path, block, name, reason)


def _rows_file(root: Path, path: Path, uri: str, files: Mapping | None) -> Path:
    """Return the local file of the rows of a leaderboard."""
    from ..data.parquet import cached_file

    if uri.startswith("s3://"):
        try:
            return Path((files or {}).get(uri) or cached_file(uri))
        except (OSError, ValueError) as exc:
            raise board_error(path, "dataset.source.uri", uri, str(exc)) from exc
    rows = (root / uri).resolve()
    if not rows.exists():
        raise board_error(path, "dataset.source.uri", uri, "File not found")
    return rows


def _dataset(path: Path, board: "Board", rows: Path, problem: str) -> dict:
    """Return the key, label and partitions: what the file says, else what the rows say."""
    from duckdb import Error

    from ..data.saved import prepared_section

    data = board.dataset
    key, test, validation = data.key, data.source.test, data.source.validation
    label = data.label.model_dump() if data.label else None
    if None in (key, label, test, validation) and rows.is_file():
        try:
            saved = prepared_section(rows, None, problem) or {}
        except Error as exc:
            reason = str(exc).splitlines()[0]
            raise board_error(path, "dataset.source.uri", data.source.uri, reason) from exc
        key = key or saved.get("key")
        label = label or saved.get("label")
        test = test or saved.get("source", {}).get("test")
        validation = validation or saved.get("split", {}).get("validation_condition")
    for block, value in (
        ("dataset.key", key),
        ("dataset.label", label),
        ("dataset.source.test", test),
    ):
        if value is None:
            hint = "Declare it, or use rows from ml task prepare"
            raise board_error(path, block, "<missing>", hint)
    return {
        "key": tuple(key),
        "label": label["definition"],
        "label_dtype": label["dtype"],
        "test": test,
        "validation": validation,
    }


def _check_columns(path: Path, board: "Board", rows: Path, dataset: dict) -> None:
    """The key and the answer are columns of the rows, and every condition compiles."""
    from duckdb import Error

    from ..data.expressions import bind_condition
    from ..evaluation.entry import board_schema

    try:
        schema = board_schema(str(rows))
    except (Error, OSError) as exc:
        uri, reason = board.dataset.source.uri, str(exc).splitlines()[0]
        raise board_error(path, "dataset.source.uri", uri, reason) from exc
    if unknown := [column for column in dataset["key"] if column not in schema]:
        raise board_error(path, "dataset.key", unknown, "The rows lack these columns")
    if dataset["label"] not in schema:
        reason = "Expected one column of the rows"
        raise board_error(path, "dataset.label.definition", dataset["label"], reason)
    conditions = {
        "dataset.source.test": dataset["test"],
        "dataset.source.validation": dataset["validation"],
        "metrics.where": board.metrics.where,
        **{f"segments.{name}": where for name, where in board.segments.items()},
    }
    for block, condition in conditions.items():
        if condition is None:
            continue
        try:
            bind_condition(condition, schema)
        except ValueError as exc:
            raise board_error(path, block, condition, str(exc)) from exc


def scoring_board(
    root: Path,
    registry: Registry,
    path: Path,
    board: "Board",
    problem: str,
    files: Mapping | None = None,
) -> BoardSpec:
    """Check the blocks of the leaderboard in path and return what it fixes for every entry.

    Files has the local copies of S3 sources that were downloaded.
    """
    _check_metrics(registry, path, board)
    rows = _rows_file(root, path, board.dataset.source.uri, files)
    dataset = _dataset(path, board, rows, problem)
    _check_answer(registry, path, board, dataset["label_dtype"])
    _check_columns(path, board, rows, dataset)
    return BoardSpec(
        name=board.name,
        version=board.version,
        uri=str(rows),
        primary=board.metrics.primary,
        where=board.metrics.where,
        tie_break=board.metrics.tie_break,
        auxiliary=board.metrics.auxiliary,
        segments=tuple(board.segments.items()),
        **dataset,
    )

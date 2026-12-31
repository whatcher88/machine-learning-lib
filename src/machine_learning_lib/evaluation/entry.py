"""The rows of a leaderboard, and the one scoring of a table of predictions on them."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ..data.dataset import _typed_target
from ..data.expressions import Condition, bind_condition, parse_condition, quote
from ..data.parquet import cached_file
from ..data.sources import Snapshot, parquet_files, parquet_relation
from ..registry import Registry
from ..types import Batch, BoardSpec, ComponentSpec, Predictions, Report
from ._operating_point import SELECT
from .scoring import evaluate
from .segments import _schema


@contextmanager
def _open(uri: str) -> Iterator[Snapshot]:
    """Open the file of a leaderboard. An S3 object is downloaded once into the shared cache."""
    import duckdb

    files = cached_file(uri) if uri.startswith("s3://") else parquet_files(Path(uri))
    with duckdb.connect() as db:
        # The plan of a run holds the digests of the scored rows, so the file needs none here.
        yield Snapshot(db, *parquet_relation(files), digest="")


def board_schema(uri: str) -> dict[str, str]:
    """The columns of the file of a leaderboard with their DuckDB types."""
    with _open(uri) as source:
        return source.schema()


def board_rows(
    board: BoardSpec,
    split: Literal["test", "validation"],
    *,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read the rows of one partition, indexed by the row key and sorted by it.

    columns=None gives every column of the file. A list gives the key, the answer, the
    columns that the leaderboard's where reads and the named ones. attrs["types"] holds the
    DuckDB types of the columns in the file, so that where is bound the same way again.
    """
    if split not in ("validation", "test"):
        raise ValueError(f"Expected validation or test rows, got {split!r}")
    condition = getattr(board, split)
    if condition is None:
        raise ValueError(
            f"The leaderboard {board.name} has no condition for its {split} rows: "
            f"dataset.source.{split}"
        )
    with _open(board.uri) as source:
        schema = source.schema()

        def bind(setting, text):
            try:
                return bind_condition(text, schema)[0]
            except ValueError as exc:
                raise ValueError(f"The leaderboard {board.name}, {setting}: {exc}") from exc

        selected = bind(f"dataset.source.{split}", condition)
        counted = set() if board.where is None else bind("metrics.where", board.where).columns
        named = (
            schema
            if columns is None
            else (*board.key, board.label, *sorted(counted), *columns)
        )
        fields = list(dict.fromkeys((*board.key, board.label, *named)))
        if unknown := [name for name in fields if name not in schema]:
            raise ValueError(f"The leaderboard {board.name} has no columns {unknown}")
        sql, params = selected.to_sql()
        rows = source.read(", ".join(map(quote, fields)), where=sql, where_args=params)

    key = list(board.key)
    if rows.empty:
        raise ValueError(f"The leaderboard {board.name} has no {split} rows")
    if rows[key].isna().any().any():
        raise ValueError(f"The leaderboard {board.name} has a null row key in {board.key}")
    if rows.duplicated(key).any():
        raise ValueError(f"The leaderboard {board.name} has duplicate row keys in {board.key}")
    if missing := int(rows[board.label].isna().sum()):
        raise ValueError(
            f"The leaderboard {board.name} has {missing} {split} rows without an answer"
        )
    rows = rows.sort_values(key).set_index(key, drop=False)
    # DuckDB gives a DATE column without any value as datetime64, which refuses to be
    # ordered against a date. As objects, its comparisons are unknown.
    for name in fields:
        if schema[name] == "DATE" and rows[name].isna().all():
            rows[name] = rows[name].astype(object)
    try:
        rows[board.label] = _typed_target(rows[board.label], board.label_dtype)
    except ValueError as exc:
        raise ValueError(
            f"The leaderboard {board.name}, {split} rows, dataset.label: {exc}"
        ) from exc
    rows.attrs["types"] = {name: schema[name] for name in fields}
    return rows


def _condition(where: str, frame: pd.DataFrame) -> Condition:
    """Bind the where of a leaderboard to the types of a table that is already read.

    The types that board_rows recorded come first. A column without one is typed by its values.
    """
    recorded = frame.attrs.get("types", {})
    types = _schema(frame)
    types.update({name: kind for name, kind in recorded.items() if name in types})
    try:
        return parse_condition(where, types)
    except ValueError as exc:
        raise ValueError(f"metrics.where: {exc}") from exc


def where_columns(where: str | None, frame: pd.DataFrame | None) -> list[str]:
    """The sorted names of the columns that the condition reads."""
    if where is None:
        return []
    if frame is None:
        raise ValueError(f"metrics.where: there is no table with the columns of {where!r}")
    return sorted(_condition(where, frame).columns)


def required_columns(
    definitions: dict, where: str | None, context: pd.DataFrame | None
) -> list[str]:
    """The sorted context columns that the measures and the where of a leaderboard read.

    The plan and the scoring hash these columns, and their two digests must be equal.
    """
    read = {
        name.removeprefix("context.")
        for definition in definitions.values()
        for name in definition["inputs"]
        if name.startswith("context.")
    }
    return sorted(read.union(where_columns(where, context)))


def counted_rows(where: str | None, rows: pd.DataFrame) -> np.ndarray:
    """Mark the rows that count for the metrics. One with an unknown condition does not."""
    if where is None:
        return np.ones(len(rows), dtype=bool)
    return _condition(where, rows).evaluate(rows).fillna(False).to_numpy(bool)


def score_entry(
    board: BoardSpec,
    rows: pd.DataFrame,
    predictions: pd.DataFrame | Predictions,
    *,
    registry: Registry | None = None,
    positive_class: int | str | None = None,
    threshold=SELECT,
) -> Report:
    """Score predictions, in any row order, on the rows of board_rows. Reads and writes nothing."""
    if not isinstance(predictions, Predictions):
        predictions = Predictions(fields=predictions)
    keys = predictions.keys
    # Predictions has checked that no key is repeated. One lookup serves the check and the order.
    found = keys.get_indexer(rows.index)
    absent = int((found < 0).sum())
    extra = len(keys) - len(np.unique(found[found >= 0]))
    if absent or extra:
        raise ValueError(
            f"The entry has {len(keys)} rows and the leaderboard has {len(rows)}: "
            f"{absent} rows of the leaderboard have no prediction and "
            f"{extra} predictions are not on it"
        )
    mask = counted_rows(board.where, rows)
    counted, found = rows[mask], found[mask]
    counts = {"rows": len(rows), "counted_rows": len(counted)}
    if counted.empty:
        return Report({}, counts=counts, undefined=dict.fromkeys(board.metrics, "no rows"))

    def in_order(frame):
        return frame.iloc[found].set_axis(counted.index)

    probabilities = predictions.probabilities
    if probabilities is not None:
        # The first of two classes with the same chance wins, so their order cannot be the config's.
        classes = sorted(probabilities, key=lambda label: (isinstance(label, str), label))
        # By position, because pandas can mistake true and false labels for a row mask.
        columns = probabilities.columns.get_indexer(classes)
        probabilities = in_order(probabilities.iloc[:, columns])
    report = evaluate(
        Batch(X=counted[[]], y=counted[board.label]),
        Predictions(in_order(predictions.fields), probabilities),
        tuple(ComponentSpec(name) for name in board.metrics),
        registry=registry,
        positive_class=positive_class,
        threshold=threshold,
    )
    return Report(report.scalars, report.tables, counts, report.undefined)

"""Keep prepared rows in the project's DuckDB file, named by their content."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from .expressions import quote
from .sources import _frame, _frame_digest, saved_digest

if TYPE_CHECKING:
    import pyarrow as pa

DATABASE = "dataset.duckdb"
PARTITIONS = ("train", "validation", "test")
LABEL_TYPES = {"binary": "bool", "multiclass": "int", "regression": "float"}


def _check(rows: object) -> pd.DataFrame:
    rows = _frame(rows, "prepare()")
    required = ("row_id", "partition", "label")
    if missing := [name for name in required if name not in rows]:
        raise ValueError(f"prepare() must also return these columns: {missing}")
    if rows.empty:
        raise ValueError("prepare() returned no rows")
    for name in required:
        empty = rows[name].isna() | rows[name].astype(str).eq("")
        if empty.any():
            raise ValueError(f"prepare() returned {empty.sum()} rows with an empty {name}")
    repeated = rows["row_id"].duplicated()
    if repeated.any():
        example = rows.loc[repeated.to_numpy(), "row_id"].iloc[0]
        raise ValueError(f"prepare() returned a repeated row_id, for example {example!r}")
    if unknown := sorted(set(rows["partition"].astype(str)) - set(PARTITIONS)):
        raise ValueError(f"Each partition must be train, validation or test, got {unknown}")
    return rows


def _table(rows: pd.DataFrame) -> tuple["pa.Table", str]:
    """Return the rows and the columns to save, with the types a Parquet source would have."""
    import pyarrow as pa

    table = pa.Table.from_pandas(rows, preserve_index=False)
    types = {}
    for field in table.schema:
        if pa.types.is_null(field.type):
            types[field.name] = "VARCHAR"
        elif pd.api.types.is_datetime64_dtype(rows[field.name]):
            # pandas holds dates as midnight timestamps.
            days = rows[field.name].dropna()
            if days.dt.normalize().equals(days):
                types[field.name] = "DATE"
    casts = ", ".join(f"{quote(k)}::{v} AS {quote(k)}" for k, v in types.items())
    return table, f"* REPLACE ({casts})" if casts else "*"


def save_rows(path: Path, rows: object, *, parameters: Mapping, script: str) -> str:
    """Save checked rows once and record every preparation that produced them."""
    import duckdb

    # The same rows in another order are the same dataset.
    rows = _check(rows).reset_index(drop=True).sort_values("row_id", ignore_index=True)
    digest = _frame_digest(rows)
    dataset_id = f"dataset_{digest[:16]}"
    recorded = json.dumps(dict(parameters), allow_nan=False)
    table, columns = _table(rows)
    with duckdb.connect(str(path)) as db:
        db.register("_ml_rows", table)
        db.execute("BEGIN")
        db.execute(
            "CREATE TABLE IF NOT EXISTS saved_datasets (dataset_id VARCHAR, sha256 VARCHAR, "
            "parameters JSON, script VARCHAR, created_at TIMESTAMPTZ)"
        )
        db.execute(
            f"CREATE TABLE IF NOT EXISTS {quote(dataset_id)} AS SELECT {columns} FROM _ml_rows"
        )
        db.execute(
            "INSERT INTO saved_datasets VALUES (?, ?, ?, ?, now())",
            [dataset_id, digest, recorded, script],
        )
        db.execute("COMMIT")
    return dataset_id


def count_rows(path: Path, dataset_id: str) -> dict[str, int]:
    """Count the rows of each partition in the order train, validation, test."""
    import duckdb

    query = f"SELECT partition, count(*) FROM {quote(dataset_id)} GROUP BY ALL"
    with duckdb.connect(str(path), read_only=True) as db:
        counts = dict(db.execute(query).fetchall())
    return {name: counts[name] for name in PARTITIONS if name in counts}


def saved_section(path: Path, dataset_id: str, problem: str) -> dict:
    """Describe saved rows the way a config's dataset section does, without its features."""
    import duckdb

    unknown = ValueError(f"Unknown dataset ID {dataset_id!r} in {path}")
    if not path.is_file():
        raise unknown
    with duckdb.connect(str(path), read_only=True) as db:
        if saved_digest(db, dataset_id) is None:
            raise unknown
    rows = {name: f"partition == '{name}'" for name in count_rows(path, dataset_id)}
    source = {"name": "duckdb", "parameters": {"database": DATABASE, "relation": dataset_id}}
    section = {"source": source, "key": ["row_id"]}
    if problem in LABEL_TYPES:
        section["label"] = {"definition": "label", "dtype": LABEL_TYPES[problem]}
    if "test" in rows:
        source["test"] = rows["test"]
    if "validation" in rows:
        section["split"] = {"method": "preassigned", "validation_condition": rows["validation"]}
    # The splitter takes the validation rows out of the training period.
    source["train"] = " or ".join(rows[k] for k in ("train", "validation") if k in rows)
    return section

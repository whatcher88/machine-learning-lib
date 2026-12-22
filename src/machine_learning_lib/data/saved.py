"""Save prepared rows under an ID made from their content, and describe them to a config."""

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .expressions import quote
from .sources import _frame, _frame_digest, parquet_relation

DATABASE = "dataset.duckdb"
REQUIRED = ("row_id", "partition", "label")
PARTITIONS = ("train", "validation", "test")
LABEL_TYPES = {"binary": "bool", "multiclass": "int", "regression": "float"}


def check_rows(rows: object) -> pd.DataFrame:
    """Return valid rows sorted by row_id, so their order does not change the ID."""
    rows = _frame(rows, "prepare()")
    if missing := [name for name in REQUIRED if name not in rows]:
        raise ValueError(f"prepare() must also return these columns: {missing}")
    if rows.empty:
        raise ValueError("prepare() returned no rows")
    for name in REQUIRED:
        empty = rows[name].isna() | rows[name].astype(str).eq("")
        if empty.any():
            raise ValueError(f"prepare() returned {empty.sum()} rows with an empty {name}")
    repeated = rows["row_id"].duplicated()
    if repeated.any():
        example = rows.loc[repeated.to_numpy(), "row_id"].iloc[0]
        raise ValueError(f"prepare() returned a repeated row_id, for example {example!r}")
    if unknown := sorted(set(rows["partition"].astype(str)) - set(PARTITIONS)):
        raise ValueError(f"Each partition must be train, validation or test, got {unknown}")
    return rows.reset_index(drop=True).sort_values("row_id", ignore_index=True)


def _register(db, rows: pd.DataFrame) -> str:
    """Return a query for the rows, with the types that a Parquet source would have."""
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
    db.register("_ml_rows", table)
    return f"SELECT * {f'REPLACE ({casts})' if casts else ''} FROM _ml_rows"


def save_rows(rows: pd.DataFrame, *, parameters: Mapping, script: str, root: Path, store=None):
    """Save checked rows once, record this preparation and return the config's source.

    The rows go to the project's bucket. A project without one keeps them in DuckDB.
    """
    digest = _frame_digest(rows)
    dataset_id = f"dataset_{digest[:16]}"
    recorded = json.dumps(dict(parameters), allow_nan=False)
    if store is not None:
        return {"uri": _save_objects(rows, store, dataset_id, digest, recorded, script)}
    _save_table(rows, root / DATABASE, dataset_id, digest, recorded, script)
    return {"parameters": {"database": DATABASE, "relation": dataset_id}}


def _save_objects(rows, store, dataset_id, digest, parameters, script) -> str:
    import duckdb

    folder = f"datasets/{dataset_id}/"
    key = folder + "rows.parquet"
    if key not in store.keys(key):
        with TemporaryDirectory() as work, duckdb.connect() as db:
            path = Path(work) / "rows.parquet"
            db.execute(f"COPY ({_register(db, rows)}) TO '{path}' (FORMAT parquet)")
            store.put(key, path.read_bytes())
    now = datetime.now(UTC)
    record = {
        "dataset_id": dataset_id,
        "sha256": digest,
        "parameters": json.loads(parameters),
        "script": script,
        "created_at": now.isoformat(),
    }
    store.put(f"{folder}prepared-{now:%Y%m%dT%H%M%S%fZ}.json", json.dumps(record).encode())
    return store.uri(key)


def _save_table(rows, path, dataset_id, digest, parameters, script) -> None:
    import duckdb

    with duckdb.connect(str(path)) as db:
        query = _register(db, rows)
        db.execute("BEGIN")
        db.execute(
            "CREATE TABLE IF NOT EXISTS saved_datasets (dataset_id VARCHAR, sha256 VARCHAR, "
            "parameters JSON, script VARCHAR, created_at TIMESTAMPTZ)"
        )
        db.execute(f"CREATE TABLE IF NOT EXISTS {quote(dataset_id)} AS {query}")
        db.execute(
            "INSERT INTO saved_datasets VALUES (?, ?, ?, ?, now())",
            [dataset_id, digest, parameters, script],
        )
        db.execute("COMMIT")


def prepared_section(path: Path, relation: str | None, problem: str) -> dict | None:
    """Complete a config whose rows have the columns that ml task prepare requires.

    Return None for any other rows. A relation selects a table of a DuckDB file.
    """
    import duckdb

    parameters = ()
    database = ":memory:"
    if relation is None:
        table, parameters = parquet_relation(path)
    else:
        table = ".".join(map(quote, relation.split(".")))
        database = str(path)
    with duckdb.connect(database, read_only=relation is not None) as db:
        columns = db.execute(f"SELECT * FROM {table} LIMIT 0", parameters).description
        if not set(REQUIRED) <= {name for name, *_ in columns}:
            return None
        found = db.execute(f"SELECT DISTINCT partition FROM {table}", parameters).fetchall()
    rows = {name: f"partition == '{name}'" for name in PARTITIONS if (name,) in found}
    # The splitter takes the validation rows out of the training period.
    source = {"train": " or ".join(rows[k] for k in ("train", "validation") if k in rows)}
    section = {"source": source, "key": ["row_id"]}
    if problem in LABEL_TYPES:
        section["label"] = {"definition": "label", "dtype": LABEL_TYPES[problem]}
    if "test" in rows:
        source["test"] = rows["test"]
    if "validation" in rows:
        section["split"] = {"method": "preassigned", "validation_condition": rows["validation"]}
    return section

"""Named, queryable DuckDB tables with lossless keys and per-run schemas."""

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def _scalar(value):
    if isinstance(value, (date, pd.Timedelta)):
        return value.isoformat()
    if isinstance(value, (Decimal, Path)):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is pd.NA or value is pd.NaT:
        return None
    raise TypeError(f"Unsupported result value {type(value).__name__}")


def canonical(data) -> str:
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"), default=_scalar)


def digest(data) -> str:
    return sha256(canonical(data).encode()).hexdigest()


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _dtype(dtype):
    if isinstance(dtype, pd.CategoricalDtype):
        return {"categories": dtype.categories.tolist(), "ordered": dtype.ordered}
    return str(dtype)


def _checksum(frame: pd.DataFrame, descriptor: dict) -> tuple[str, int]:
    # Include row order, the logical schema and the original index. The same
    # representation is used for locally produced and remotely staged tables.
    header = canonical(descriptor).encode()
    checksum = sha256(header)
    size = len(header)
    for row in frame.itertuples(index=False, name=None):
        values = [None if pd.api.types.is_scalar(v) and pd.isna(v) else v for v in row]
        encoded = b"\n" + canonical(values).encode()
        checksum.update(encoded)
        size += len(encoded)
    return checksum.hexdigest(), size


@dataclass(frozen=True)
class Table:
    frame: pd.DataFrame
    descriptor: dict
    sha256: str
    size: int

    @classmethod
    def prepare(cls, frame: pd.DataFrame):
        if not isinstance(frame, pd.DataFrame) or isinstance(frame.columns, pd.MultiIndex):
            raise TypeError("Expected an output DataFrame with flat columns")
        names = [str(name) for name in frame.columns]
        occupied = {name.casefold() for name in names}
        if len(names) != len(occupied) or occupied & {"run_id", "_row_no", ""}:
            raise ValueError("Expected distinct output columns outside run_id and _row_no")

        # Preserve meaningful key names where possible. Reserve separate physical
        # names for unnamed axes and keys also retained as ordinary columns.
        axes = []
        for i, name in enumerate(frame.index.names):
            axis = str(name) if name else f"_index_{i}"
            while axis.casefold() in occupied | {"run_id", "_row_no"}:
                axis = "_" + axis
            occupied.add(axis.casefold())
            axes.append(axis)
        indexed = frame.rename_axis(axes).reset_index()
        indexed.columns = axes + names
        descriptor = {
            "schema_version": 1,
            "columns": frame.columns.tolist(),
            "column_name": frame.columns.name,
            "axis_columns": axes,
            "index_names": list(frame.index.names),
            "dtypes": [_dtype(dtype) for dtype in indexed.dtypes],
            "row_count": len(frame),
        }
        if isinstance(frame.index, pd.RangeIndex):
            descriptor["range"] = [frame.index.start, frame.index.stop, frame.index.step]
        # Heterogeneous Python objects otherwise undergo implicit conversion to
        # varchar or struct during registration, losing their original types.
        encoded = []
        for name in indexed:
            if indexed[name].dtype != object:
                continue
            kind = pd.api.types.infer_dtype(indexed[name], skipna=True)
            if kind.startswith("mixed"):
                encoded.append(name)
                indexed[name] = indexed[name].map(canonical)
            elif kind == "decimal":
                descriptor["exact_decimal"] = True
        descriptor["json_columns"] = encoded
        checksum, size = _checksum(indexed, descriptor)
        return cls(indexed, descriptor, checksum, size)

    def write(self, db, run_id: str, key: str):
        # Keep incompatible schemas separate. The public view aligns their columns
        # by name, while table(key) reads only the exact physical schema for this run.
        data = self.frame.assign(_row_no=np.arange(len(self.frame)))
        db.register("_staged_frame", data)
        try:
            columns = db.execute("DESCRIBE _staged_frame").fetchall()
            relation = "t_" + digest([key, columns])
            db.execute(f"""
                CREATE TABLE IF NOT EXISTS outputs.{relation} AS
                SELECT NULL::VARCHAR AS run_id, * FROM _staged_frame LIMIT 0
            """)
            db.execute(f"INSERT INTO outputs.{relation} SELECT ?, * FROM _staged_frame", [run_id])
        finally:
            db.unregister("_staged_frame")
        db.execute(
            "INSERT INTO task_tables VALUES (?, ?, ?, ?)",
            [run_id, key, relation, canonical(self.descriptor)],
        )
        relations = db.execute(
            "SELECT DISTINCT relation_name FROM task_tables WHERE output_key=? ORDER BY 1",
            [key],
        ).fetchall()
        union = " UNION ALL BY NAME ".join(
            f"SELECT * FROM outputs.{_quote(name)}" for (name,) in relations
        )
        db.execute(f"CREATE OR REPLACE VIEW main.{_quote(key)} AS {union}")


def read_table(db, run_id: str, key: str) -> pd.DataFrame:
    row = db.execute(
        """
        SELECT relation_name, descriptor, sha256, size_bytes
        FROM task_tables JOIN artifacts USING (run_id, output_key)
        WHERE run_id=? AND output_key=?
    """,
        [run_id, key],
    ).fetchone()
    if not row:
        raise KeyError(f"No table {key!r} in run {run_id!r}")
    relation, descriptor, expected_hash, expected_size = row
    schema = json.loads(descriptor)
    if schema.get("schema_version") != 1:
        raise ValueError("Unsupported table schema version")
    query = db.execute(
        f"""
        SELECT * EXCLUDE (run_id, _row_no) FROM outputs.{_quote(relation)}
        WHERE run_id=? ORDER BY _row_no
    """,
        [run_id],
    )
    if schema.get("exact_decimal"):
        # A direct pandas fetch would round exact decimal operands to doubles.
        names = [col[0] for col in query.description]
        frame = pd.DataFrame.from_records(query.fetchall(), columns=names)
    else:
        frame = query.df(date_as_object=True)
    for name, dtype in zip(frame, schema["dtypes"], strict=True):
        if isinstance(dtype, dict):
            dtype = pd.CategoricalDtype(**dtype)
        frame[name] = frame[name].astype(dtype)
    if _checksum(frame, schema) != (expected_hash, expected_size):
        raise ValueError(f"Corrupt result table {key!r}")
    for name in schema["json_columns"]:
        frame[name] = pd.Series([json.loads(v) for v in frame[name]], dtype=object)
    frame = frame.set_index(schema["axis_columns"])
    frame.index.names = schema["index_names"]
    if "range" in schema:
        frame.index = pd.RangeIndex(*schema["range"], name=frame.index.name)
    elif isinstance(frame.index, pd.RangeIndex):
        # Pandas may infer a range from a materialized integer axis. Preserve
        # the original descriptor when verifying a staged copy in another store.
        frame.index = pd.Index(frame.index.to_numpy(), name=frame.index.name)
    frame.columns = pd.Index(schema["columns"], name=schema["column_name"])
    return frame

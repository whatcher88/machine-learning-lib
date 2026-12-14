"""Read-only local sources sharing projection, predicate and column semantics."""

import inspect
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ..registry import Registry
from ..types import DatasetSpec
from .expressions import quote

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


@dataclass(frozen=True)
class Snapshot:
    db: "DuckDBPyConnection"
    relation: str
    parameters: tuple
    digest: str

    def schema(self) -> dict[str, str]:
        query = self.db.execute(f"SELECT * FROM {self.relation} LIMIT 0", self.parameters)
        return {name: str(kind) for name, kind, *_ in query.description}

    def read(
        self,
        fields: str,
        *,
        field_args=(),
        where: str = "TRUE",
        where_args=(),
    ) -> pd.DataFrame:
        query = self.db.execute(
            f"SELECT {fields} FROM {self.relation} WHERE {where}",
            [*field_args, *self.parameters, *where_args],
        )
        # DuckDB's default pandas conversion rounds DECIMAL operands to floats.
        if any(str(kind).startswith("DECIMAL") for _, kind, *_ in query.description):
            return pd.DataFrame.from_records(
                query.fetchall(),
                columns=[name for name, *_ in query.description],
            )
        return query.df(date_as_object=True)


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _frame_digest(frame: pd.DataFrame) -> str:
    digest = sha256(
        json.dumps(list(zip(frame.columns, map(str, frame.dtypes), strict=True))).encode()
    )
    rows = pd.util.hash_pandas_object(frame, index=False)
    digest.update(rows.to_numpy(dtype="<u8").tobytes())
    return digest.hexdigest()


def _frame(value: object, component: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"{component} must return a pandas DataFrame")
    if not value.columns.is_unique or not all(isinstance(c, str) for c in value.columns):
        raise ValueError(f"{component} must return unique named columns")
    return value


def _project_frame(spec: DatasetSpec, registry: Registry) -> pd.DataFrame:
    entry = registry.lookup("source", spec.source)
    # Source parameters may be consumed by the constructor, or via read(spec).
    ctor = entry.symbol
    params = spec.parameters if inspect.isclass(ctor) and inspect.signature(ctor).parameters else {}
    source = entry.create(**params)
    read = getattr(source, "read", source)
    return _frame(read(spec), spec.source)


def _parquet(db: "DuckDBPyConnection", path: Path) -> Snapshot:
    if path.is_file():
        return Snapshot(
            db, "read_parquet(?, hive_partitioning=false)", (str(path),), _file_digest(path)
        )
    parts = sorted(path.rglob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No Parquet files in {path}")
    names = [str(file) for file in parts]
    # Relative paths matter for hive partition values, but not the storage root.
    members = [(str(file.relative_to(path)), _file_digest(file)) for file in parts]
    identity = sha256(json.dumps(members).encode()).hexdigest()
    return Snapshot(db, "read_parquet(?, union_by_name=true)", (names,), identity)


def _duckdb(db: "DuckDBPyConnection", spec: DatasetSpec) -> Snapshot:
    if spec.parameters.get("read_only", True) is not True:
        raise ValueError("DuckDB dataset must be read_only")
    relation = spec.parameters.get("relation")
    parts = relation.split(".") if isinstance(relation, str) else []
    if len(parts) not in (1, 2) or not all(part.isidentifier() for part in parts):
        raise ValueError("Expected a DuckDB relation name or schema.relation")
    identity = sha256(json.dumps([_file_digest(spec.uri), relation]).encode()).hexdigest()
    return Snapshot(db, ".".join(map(quote, parts)), (), identity)


@contextmanager
def open_snapshot(
    spec: DatasetSpec,
    registry: Registry,
    frame: pd.DataFrame | None,
) -> Iterator[Snapshot]:
    """Keep a single source connection open across the audit and projected reads."""
    import duckdb

    if spec.source in ("duckdb", "parquet") and not spec.uri.exists():
        raise FileNotFoundError(spec.uri)
    if frame is not None and spec.source != "frame":
        raise ValueError("Only a frame source accepts a supplied DataFrame")
    warehouse = spec.source == "duckdb"
    with duckdb.connect(str(spec.uri) if warehouse else ":memory:", read_only=warehouse) as db:
        if warehouse:
            source = _duckdb(db, spec)
        elif spec.source == "parquet":
            source = _parquet(db, spec.uri)
        else:
            if spec.source == "frame":
                if frame is None:
                    raise ValueError("Supply frame= for a frame source")
                frame = _frame(frame, spec.source)
            else:
                frame = _project_frame(spec, registry)
            source = Snapshot(db, "_ml_frame", (), _frame_digest(frame))

        if spec.processors and frame is None:
            frame = source.read("*")
        if frame is not None:
            frame = frame.copy(deep=True)
            for component in spec.processors:
                processor = registry.lookup("processor", component.name).create(
                    **component.parameters
                )
                process = getattr(processor, "process", processor)
                frame = _frame(process(frame), component.name)
            for col in (spec.time_col, spec.availability_column):
                if (
                    col in frame
                    and pd.api.types.is_datetime64_any_dtype(frame[col])
                    and frame[col].dt.normalize().equals(frame[col])
                ):
                    frame[col] = frame[col].dt.date
            db.register("_ml_frame", frame)
            source = Snapshot(db, "_ml_frame", (), source.digest)
        yield source

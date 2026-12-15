"""A temporary, versioned result envelope shared by the local worker and parent."""

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ..types import Headline, TaskResult


def write_result(work: Path, result: TaskResult) -> None:
    tables = []
    for index, (name, frame) in enumerate(result.tables.items()):
        # Preserve RangeIndex metadata as well as explicit keyed indexes. Both
        # participate in table checksums when a completed run changes stores.
        frame.to_parquet(work / f"table-{index}.parquet", index=None)
        tables.append({"name": name, "rows": len(frame), "columns": list(frame.columns)})
    body = {
        "version": result.schema_version,
        "metrics": result.metrics,
        "diagnostics": result.diagnostics,
        "selected_point": result.selected_point,
        "headline": asdict(result.headline) if result.headline else None,
        "tables": tables,
    }
    (work / "result.json").write_text(json.dumps(body, allow_nan=False))


def read_result(work: Path) -> TaskResult:
    data = json.loads((work / "result.json").read_text())
    if data["version"] != 1:
        raise ValueError("Unsupported task result version")
    tables = {}
    for index, table in enumerate(data["tables"]):
        frame = pd.read_parquet(work / f"table-{index}.parquet")
        name = table["name"]
        if name in tables or len(frame) != table["rows"] or list(frame.columns) != table["columns"]:
            raise ValueError(f"Invalid result table descriptor {name!r}")
        tables[name] = frame
    return TaskResult(
        data["metrics"],
        tables,
        data["diagnostics"],
        data["selected_point"],
        headline=Headline(**data["headline"]) if data.get("headline") else None,
    )

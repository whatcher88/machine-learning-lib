"""Copy the runs of one W&B project into plain values. Nothing is written to W&B."""

import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from ..tracking.publication import NOT_RUNS, PublicationConflict, PublicationDelay
from ..tracking.wandb import _record, verified_record

_WORKERS = 6


def _saved(remote) -> dict:
    # Another tool can keep any JSON under the same key.
    record = _record(remote)
    return record if isinstance(record, dict) else {}


def _identity(remote):
    """Return the library project and run ID, or None for a run that others logged."""
    if project := _saved(remote).get("project_name"):
        return project, remote.id
    project, _, run_id = str(remote.config.get("started", "")).rpartition("/")
    return (project, run_id) if project and run_id == remote.id else None


def _unfinished(remote, project_name):
    """Describe a run without a verified record. Leave out its scores."""
    known = {**dict(remote.summary), **_saved(remote)}
    keys = (
        "experiment_id",
        "hypothesis",
        "agent",
        "actor",
        "backend",
        "leaderboard",
        "leaderboard_version",
    )
    return {
        "run_id": remote.id,
        "project_name": project_name,
        "template": remote.group,
        "task": remote.job_type,
        "status": "failed" if remote.state in ("crashed", "failed") else "running",
        "started_at": known.get("started_at") or remote.created_at,
        "headline": None,
        "metrics": {},
        **{key: known.get(key) for key in keys},
    }


def _curves(remote) -> list[dict]:
    """One series per split, metric and fit.

    The rows that hold the tables have no iteration. An interrupted writer can repeat
    an iteration, so the last value wins.
    """
    series = defaultdict(dict)
    for row in remote.scan_history():
        step = row.get("iteration")
        if step is None:
            continue
        for name, value in row.items():
            if name.startswith("curves/") and type(value) in (int, float) and math.isfinite(value):
                series[name][step] = value
    result = []
    for name, points in sorted(series.items()):
        fit, _, rest = name.removeprefix("curves/").rpartition("/")
        fit, _, split = fit.rpartition("/")
        steps = sorted(points)
        values = [float(f"{points[step]:.6g}") for step in steps]
        result.append({"fit": fit, "split": split, "metric": rest, "x": steps, "y": values})
    return result


def _table(remote, summary, name, folder) -> list[dict]:
    path = summary[name]["path"]
    remote.file(path).download(root=str(folder), replace=True).close()
    table = json.loads((Path(folder) / path).read_text())
    rows = [[None if v != v else v for v in row] for row in table["data"]]  # NaN is not JSON.
    return [dict(zip(table["columns"], row, strict=True)) for row in rows]


def _importance(rows) -> dict:
    """Average the fits, as the W&B chart does."""
    values = defaultdict(list)
    for row in rows:
        if row["value"] is not None:
            values[row["feature"]].append(row["value"])
    means = {name: sum(v) / len(v) for name, v in values.items()}
    return {
        "scale": rows[0].get("scale") if rows else None,
        "values": dict(sorted(means.items(), key=lambda item: -abs(item[1]))),
    }


def _details(remote) -> dict:
    """Curves and tables explain a score. A missing one is named and never hides the run."""
    summary = dict(remote.summary)
    details, missing = {"curves": [], "importance": None, "folds": []}, []
    results = {}

    def read(name, load):
        try:
            details[name] = load()
        except Exception as exc:  # noqa: BLE001 - the scores are still worth showing
            missing.append(f"{name} ({type(exc).__name__})")

    if any(key.startswith("curves/") for key in summary):
        read("curves", lambda: _curves(remote))
    with TemporaryDirectory() as folder:
        if "feature_importance" in summary:
            read(
                "importance",
                lambda: _importance(_table(remote, summary, "feature_importance", folder)),
            )
        if "folds" in summary:
            read("folds", lambda: _table(remote, summary, "folds", folder))
        for key in sorted(k for k in summary if k.startswith("results/")):
            try:
                results[key.removeprefix("results/")] = _table(remote, summary, key, folder)
            except Exception as exc:  # noqa: BLE001 - as above
                missing.append(f"{key} ({type(exc).__name__})")
    return {**details, "results": results, "missing": missing}


def _read(remote, provider_project):
    identity = _identity(remote)
    if identity is None:
        return None
    project_name, run_id = identity
    try:
        record = verified_record(remote, project_name, run_id, provider_project)
        state = "verified" if record else "stopped"
    except PublicationDelay:
        record, state = None, "pending"
    except PublicationConflict:
        record, state = None, "disputed"
    row = {
        "state": state,
        "record": record or _unfinished(remote, project_name),
        "settings": json.loads(json.dumps(remote.config.get("settings") or {}, default=dict)),
    }
    if remote.job_type not in NOT_RUNS:
        row.update(_details(remote))
    return row


def read_runs(client, path: str) -> tuple[list[dict], int]:
    """Return every library run in ENTITY/PROJECT and the number of other runs."""
    provider_project = path.rpartition("/")[2]
    remotes = list(client.Api().runs(path))
    with ThreadPoolExecutor(_WORKERS) as pool:
        rows = list(pool.map(lambda remote: _read(remote, provider_project), remotes))
    runs = [row for row in rows if row is not None]
    return runs, len(rows) - len(runs)

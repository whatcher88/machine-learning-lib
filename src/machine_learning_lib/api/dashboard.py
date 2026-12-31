"""Build the local HTML leaderboard from the runs that W&B holds."""

import os
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..config.discovery import tracked_project
from ..dashboard import arrange, read_runs, render
from ..tracking import WandbTracker


def _write(path: Path, text: str) -> None:
    """Replace the previous page in one step, readable only by its owner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as staged:
        staged.write(text)
    os.replace(staged.name, path)


def _source(entity, name, client):
    entity = entity or os.environ.get("WANDB_ENTITY") or client.Api().default_entity
    if not entity:
        raise ValueError("A W&B entity is required")
    return f"{entity}/{name}"


def dashboard(*, project=None, wandb=None, output=None, client=None) -> dict:
    """Read a W&B project and write one HTML page. Neither W&B nor the local runs change.

    Without wandb, use the tracking section of mlproject.yaml. The page then covers every
    model that shares that file and its W&B project. A model with its own W&B project gets
    its own page, in its folder.
    """
    client = client or WandbTracker().client
    if wandb is not None:
        if wandb.count("/") != 1 or not all(wandb.split("/")):
            raise ValueError("Expected ENTITY/PROJECT")
        path, folder, rules = wandb, Path.cwd() / "exports", {}
    else:
        tracked = tracked_project(project)
        path = _source(tracked.entity, tracked.name, client)
        folder, rules = tracked.folder, tracked.rules
    rows, others = read_runs(client, path)
    boards = arrange(rows, rules=rules)
    data = {"source": path, "read_at": datetime.now(UTC).isoformat(), "boards": boards}
    target = Path(output).expanduser().resolve() if output else folder / "dashboard.html"
    _write(target, render(data))
    warnings = [
        f"{run['id']}: could not read {', '.join(run['missing'])}"
        for board in boards
        for run in board["runs"]
        if run["missing"]
    ]
    return {
        "path": str(target),
        "source": path,
        "leaderboards": [
            {
                "name": board["name"],
                "project": board["project"],
                "version": board["version"],
                "runs": len(board["runs"]),
                "ranked": sum(run["rank"] is not None for run in board["runs"]),
            }
            for board in boards
        ],
        "other_runs": others,
        "warnings": warnings,
    }

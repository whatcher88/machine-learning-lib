"""CLI arguments for the project-scoped experiment queries."""

import json
import sys
from pathlib import Path

from .. import api

COMMANDS = {
    "runs": api.list_runs,
    "experiments": api.list_experiments,
    "experiment": api.get_experiment,
    "finish-experiment": api.finish_experiment,
    "folds": api.fold_summary,
    "compare": api.compare_runs,
    "leaderboard": api.leaderboard,
    "segments": api.segments,
    "findings": api.findings,
    "publish": api.publish,
    "report": api.report,
    "sync": api.sync,
    "db": None,
}


def arguments(command, sub):
    if command == "db":
        sub.add_argument("operation", choices=("status", "schema"))
    if command in {"runs", "sync"}:
        scope = sub.add_mutually_exclusive_group(required=command == "sync")
        scope.add_argument("--run-id")
        scope.add_argument("--template")
        sub.add_argument("--task")
    if command == "sync":
        source = sub.add_mutually_exclusive_group()
        source.add_argument("--profile", help="Sync from a trusted SageMaker profile")
        source.add_argument("--from-project", type=Path, help="Trusted source project directory")
    if command in {"experiment", "finish-experiment"}:
        sub.add_argument("experiment_id")
    if command == "finish-experiment":
        sub.add_argument("--status", choices=("completed", "abandoned"), default="completed")
        sub.add_argument("--conclusion", required=True)
        sub.add_argument("--best-run-id")
        sub.add_argument("--next-experiment")
    if command == "experiments":
        sub.add_argument("--status", choices=("open", "completed", "abandoned"))
    if command in {"experiments", "experiment"}:
        sub.add_argument("--limit", type=int, default=50)
    if command == "runs":
        sub.add_argument("--experiment-id")
        sub.add_argument("--experiment-label")
        sub.add_argument("--status", choices=("running", "completed", "failed"))
        sub.add_argument("--limit", type=int, default=50)
    if command in {"folds", "report", "compare"}:
        sub.add_argument("run_id")
    if command == "compare":
        sub.add_argument("baseline_run_id")
        sub.add_argument("--segments", action="store_true")
    if command == "report":
        sub.add_argument("--stdin", required=True, action="store_true", help="Read a JSON finding")
    if command == "publish":
        sub.add_argument("run_id", nargs="?")
        sub.add_argument("--experiment-id", help="Send the conclusion of a closed experiment")
        sub.add_argument("--finding-id")
    if command == "findings":
        sub.add_argument("name", nargs="?")
        sub.add_argument("--run-id")
        sub.add_argument("--version", type=int)
        sub.add_argument("--include-failures", action="store_true")
    if command == "leaderboard":
        sub.add_argument("name", nargs="?", help="Left out, the leaderboard of the folder")
        sub.add_argument("--source", choices=("local", "wandb"), default="local")
        sub.add_argument("--task")
        sub.add_argument("--fold-plan")
        sub.add_argument("--version", type=int)
    if command == "segments":
        sub.add_argument("name", nargs="?", help="Left out, the leaderboard of the folder")
        sub.add_argument("--metric", help="Left out, the primary metric")
        sub.add_argument(
            "--entry",
            action="append",
            help="A run ID or a config name to open with every metric. Repeat it for more",
        )


def execute(command, kwargs):
    if command == "db":
        method = api.db_status if kwargs.pop("operation") == "status" else api.db_schema
        return method(**kwargs)
    if command == "report":
        kwargs.pop("stdin")
        kwargs["finding"] = json.load(sys.stdin)
    return COMMANDS[command](**kwargs)

"""The ml command uses the same application functions as Python."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .. import api
from . import charts, cloud, dashboard, experiments, task


def _request_options(sub):
    """The options of every command that plans a run, so that their lists cannot drift."""
    sub.add_argument("--profile")
    sub.add_argument("--request-id")
    sub.add_argument("--agent")
    sub.add_argument("--actor")
    sub.add_argument("--experiment-id", help="Reuse this ID for related tasks")
    sub.add_argument("--experiment-label")
    sub.add_argument("--baseline-run-id")
    sub.add_argument("--max-runs", type=int)
    sub.add_argument("--max-seconds", type=int)
    sub.add_argument("--max-test-runs", type=int)
    sub.add_argument("--hypothesis")
    sub.add_argument("--parent-run-id")
    sub.add_argument(
        "--leaderboard",
        dest="log_to_leaderboard",
        action=argparse.BooleanOptionalAction,
        default=None,
    )


def _parser():
    parser = argparse.ArgumentParser(
        prog="ml", description="Validate, train and inspect local or cloud models"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (
        "components",
        "validate",
        "submit",
        "job",
        "image",
        "run",
        "inspect",
        "export",
        "table",
        "chart",
        "dashboard",
        "task",
        "package",
        "evaluate",
        *experiments.COMMANDS,
    ):
        # The options after "ml task prepare", --help included, belong to dataset.py.
        own = {"add_help": False, "allow_abbrev": False} if command == "task" else {}
        sub = commands.add_parser(command, **own)
        sub.add_argument("--project", type=Path)
        sub.add_argument("--json", action="store_true", help="Write machine-readable output")
        cloud.arguments(command, sub)
        if command == "chart":
            charts.arguments(sub)
        if command == "dashboard":
            dashboard.arguments(sub)
        if command == "task":
            task.arguments(sub)
        if command in experiments.COMMANDS:
            experiments.arguments(command, sub)
        if command == "components":
            sub.add_argument("--kind")
        if command == "package":
            sub.add_argument("name", help="The package file packages/NAME.yaml of the project")
        if command == "evaluate":
            # The leaderboard of the folder names the data, so there is no option for it.
            sub.add_argument(
                "entry",
                help="A saved package of the project, or ../FOLDER/RUN_ID for one saved model",
            )
            sub.add_argument("--score-on", choices=("test", "validation"), default="test")
            _request_options(sub)
        if command in ("validate", "run", "submit"):
            sub.add_argument("model")
            sub.add_argument("--task", default="train")
            _request_options(sub)
            sub.add_argument("--source", help="Frozen model URI or run ID for evaluate")
            sub.add_argument(
                "--source-run-id", help="Replay the training run's pinned scoring plan"
            )
            sub.add_argument("--segments-file", type=Path, help="New report definitions for replay")
        if command == "validate":
            sub.add_argument("--show-resolved", action="store_true")
        if command in ("run", "submit", "evaluate"):
            sub.add_argument("--retry-failed", action="store_true")
        if command in ("inspect", "export", "table"):
            sub.add_argument("run_id")
        if command == "table":
            sub.add_argument("name")
            sub.add_argument("--dimension")
            sub.add_argument("--limit", type=int)
        if command == "export":
            sub.add_argument("name", nargs="?", default="model")
            sub.add_argument("--path", type=Path)
            sub.add_argument("--format", choices=("csv", "parquet"))
    return parser


def _execute(command, kwargs):
    if command == "chart":
        return charts.execute(kwargs)
    if command == "dashboard":
        return dashboard.execute(kwargs)
    if command in ("image", "job", "submit"):
        return cloud.execute(command, kwargs)
    if command in experiments.COMMANDS:
        return experiments.execute(command, kwargs)
    if command == "components":
        return api.components(**kwargs)
    if command == "validate":
        detailed = kwargs.pop("show_resolved")
        plan = api.validate(**kwargs)
        if detailed:
            return plan
        return {
            k: plan[k]
            for k in (
                "model_name",
                "experiment_id",
                "experiment",
                "task",
                "profile",
                "backend",
                "resources",
                "options",
                "leaderboard",
                "log_to_leaderboard",
                "agent",
                "fingerprints",
            )
        }
    if command == "run":
        return api.describe(api.run(**kwargs))
    if command == "package":
        return asdict(api.package(**kwargs))
    if command == "evaluate":
        return api.describe(api.evaluate(**kwargs))
    if command == "inspect":
        return api.inspect_run(**kwargs)
    if command == "table":
        run = api.get_run(kwargs["run_id"], project=kwargs["project"])
        frame = run.table(kwargs["name"], dimension=kwargs["dimension"])
        if kwargs["limit"] is not None:
            if not 1 <= kwargs["limit"] <= 1000:
                raise ValueError("Expected a limit between 1 and 1000")
            frame = frame.head(kwargs["limit"])
        if kwargs["name"] != "segments":
            frame = frame.reset_index()
        return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=15))
    if command == "export":
        return {"path": str(api.export(**kwargs))}
    raise ValueError(f"Unknown command {command}")


def main(argv=None):
    parser = _parser()
    args, rest = parser.parse_known_args(argv)
    args = vars(args)
    command, compact = args.pop("command"), args.pop("json")
    if rest and command != "task":
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    try:
        body = task.execute(args, rest) if command == "task" else _execute(command, args)
        print(json.dumps(body, indent=None if compact else 2, sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:  # noqa: BLE001 - present application and component errors at the CLI boundary
        error = {"error": type(exc).__name__, "message": str(exc)}
        print(json.dumps(error) if compact else f"ml: {exc}", file=sys.stderr)
        return 2

"""Resolve task data and the project reference inside the isolated worker."""

from pathlib import Path

from ..config._yaml import read_yaml
from ..data import load_dataset
from ..ranking import LeaderboardSpec, freeze, resolve_logging
from ..tasks.experiments import experiment_dataset


def task_dataset(project, request, frame=None, replay=None):
    policy = request.trainer
    params = request.options.parameters
    folded = request.task == "cross_validation" or params.get("cv") == "cross_validation"
    return load_dataset(
        experiment_dataset(request),
        registry=project.registry,
        frame=frame,
        cv=params if folded else None,
        gap_days=policy.gap_days,
        inner_validation_days=policy.inner_validation_days,
        correction_days=policy.correction_days,
        calibration_days=policy.calibration_days,
        train_filters=policy.train_filters,
        score_only=request.options.score_on if request.task == "evaluate" else None,
        replay=replay["plan"]["partitions"] if replay else None,
    )


def board_spec(project, name=None):
    """Read the leaderboard of the folder, or else the named one of the shared folder."""
    own = project.board_name()
    if own is not None:
        if name is not None and name != own:
            raise ValueError(f"The leaderboard of this folder is {own}, not {name}")
        return LeaderboardSpec.model_validate(read_yaml(project.board_file)[0])
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Expected a leaderboard name")
    data, _ = read_yaml(project.leaderboards / f"{name}.yaml")
    spec = LeaderboardSpec.model_validate(data)
    if spec.name != name:
        raise ValueError("Leaderboard name differs from its filename")
    return spec


def bind_board(project, resolution, plan, frame, override, files=None):
    """Derive the comparison identity from the named train recipe before reservation."""
    board = resolution.leaderboard
    enabled = resolve_logging(
        board.name if board else None,
        enabled=board.enabled if board else False,
        task=resolution.task_logging,
        override=override,
    )
    if plan.get("source_run_id") or plan["task"] == "adversarial_validation":
        enabled = False
    plan["log_to_leaderboard"] = enabled
    if not board:
        return
    if not enabled and not project.board_path(board.name).is_file():
        return
    spec = board_spec(project, board.name)
    plan["leaderboard"]["version"] = spec.version
    if plan["task"] == "train" and plan["model_name"] == spec.reference:
        baseline = plan
    else:
        reference = project.plan(spec.reference, task="train", files=files)
        data = task_dataset(project, reference.request, frame)
        baseline = reference.execution_plan(data, package_digest=plan["package_digest"])
    plan["ranking_reference"] = freeze(spec, baseline).model_dump(mode="json")

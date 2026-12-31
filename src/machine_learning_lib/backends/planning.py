"""Resolve task data and the project reference inside the isolated worker."""

from dataclasses import replace
from pathlib import Path

from ..config._yaml import read_yaml
from ..data import FoldDataset, load_dataset
from ..evaluation.entry import board_rows, counted_rows, where_columns
from ..ranking import freeze, leaderboard_spec, resolve_logging
from ..tasks.experiments import experiment_dataset
from ..types import Batch


def task_dataset(project, request, frame=None, replay=None):
    policy = request.trainer
    params = request.options.parameters
    folded = request.task == "cross_validation" or params.get("cv") == "cross_validation"
    dataset = load_dataset(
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
    return on_board(dataset, request)


def on_board(dataset, request):
    """Put the scoring batch on the rows of the leaderboard, in its order and with its answer.

    The manifest stays the one of the model.
    """
    board = request.board
    if board is None:
        return dataset
    split = request.options.score_on
    batch = dataset.scoring_data(split)
    rows = board_rows(board, split, columns=())
    names = list(batch.keys.names)
    same_key = names == list(board.key)
    found = batch.keys.get_indexer(rows.index) if same_key else [-1] * len(rows)
    missing = sum(position < 0 for position in found)
    extra = len(batch.keys) - (len(rows) - missing)
    if missing or extra:
        reason = (
            f"{request.model_name} has {len(batch.keys)} {split} rows and the leaderboard "
            f"{board.name} has {len(rows)}: {missing} rows of the leaderboard are missing and "
            f"{extra} are not on it. Check dataset.filters, trainer.filters.eval and the {split} "
            "rows of the config"
        )
        if not same_key:
            reason += f". Its key is {names} and the key of the leaderboard is {list(board.key)}"
        raise ValueError(reason)
    if not counted_rows(board.where, rows).any():
        raise ValueError(
            f"The leaderboard {board.name} counts none of its {split} rows: "
            f"metrics.where = {board.where!r}. Change the condition or the rows"
        )

    def in_order(frame):
        return None if frame is None else frame.iloc[found].set_axis(rows.index)

    context = None
    if read := where_columns(board.where, rows):
        context = rows[read]
        context.attrs["types"] = rows.attrs["types"]
    scored = Batch(
        X=in_order(batch.X),
        y=rows[board.label],
        context=context,
        inference_context=in_order(batch.inference_context),
    )
    if isinstance(dataset, FoldDataset):
        return replace(dataset, test=scored)
    return replace(dataset, batches={**dataset.batches, split: scored})


def board_spec(project, name=None):
    """Read the leaderboard of the folder, or else the named one of the shared folder."""
    own = project.board_name()
    if own is not None:
        if name is not None and name != own:
            raise ValueError(f"The leaderboard of this folder is {own}, not {name}")
        return leaderboard_spec(read_yaml(project.board_file)[0])
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Expected a leaderboard name")
    data, _ = read_yaml(project.leaderboards / f"{name}.yaml")
    spec = leaderboard_spec(data)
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
    if resolution.request.board and plan["options"]["score_on"] != "test":
        plan["log_to_leaderboard"] = False  # A leaderboard ranks scores on its test rows.
        return
    if plan["task"] == "train" and plan["model_name"] == spec.reference:
        baseline = plan
    else:
        reference = project.plan(spec.reference, task="train", files=files)
        data = task_dataset(project, reference.request, frame)
        baseline = reference.execution_plan(data, package_digest=plan["package_digest"])
    plan["ranking_reference"] = freeze(spec, baseline).model_dump(mode="json")

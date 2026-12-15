"""Execute one task and validate its result before publication."""

from dataclasses import replace
from math import isfinite

import pandas as pd

from ..types import TaskResult
from .aggregation import headline
from .context import LocalTaskContext
from .cross_validation import CrossValidationTask
from .train import EvaluateTask, TrainTask


def run_task(ctx: LocalTaskContext) -> TaskResult:
    name = ctx.request.task
    if name == "train":
        task = TrainTask()
    elif name == "cross_validation":
        task = CrossValidationTask()
    elif name == "evaluate":
        if ctx.predictor is None:
            raise ValueError("Evaluation requires a frozen model")
        task = EvaluateTask(ctx.predictor)
    else:
        from .experiments import uses_task_settings

        entry = ctx.project.registry.lookup("task", name)
        task = (
            entry.create() if uses_task_settings(entry) else entry.create(**ctx.options.parameters)
        )
    result = task.run(ctx)
    if not isinstance(result, TaskResult) or result.schema_version != 1:
        raise ValueError("Expected a version 1 TaskResult")
    if any(not isfinite(value) for value in result.metrics.values()):
        raise ValueError("Expected finite task metrics")
    if name in {"train", "evaluate"} and ctx.options.score_on == "test":
        result = replace(
            result,
            selected_point=name,
            headline=headline(ctx.request.trainer, name, result.metrics, 1, None),
        )
    if (result.model is not None) != (name == "train"):
        raise ValueError("Only train publishes a model")
    for key, frame in result.tables.items():
        if not key or not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            raise ValueError(f"Invalid output table {key!r}")
    return result

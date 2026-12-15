"""Single-fit training and evaluation of a frozen predictor."""

from dataclasses import replace

from ..contracts import Task, TaskContext
from ..types import TaskResult
from .scoring import score_fit


class TrainTask(Task):
    def run(self, ctx: TaskContext) -> TaskResult:
        model, fit = ctx.fit(ctx.training_data())
        batch = ctx.scoring_data(ctx.options.score_on)
        return replace(score_fit(ctx, model, batch, point_id="train", fit=fit), model=model)


class EvaluateTask(Task):
    def __init__(self, predictor):
        self.predictor = predictor

    def run(self, ctx: TaskContext) -> TaskResult:
        batch = ctx.scoring_data(ctx.options.score_on)
        return score_fit(ctx, self.predictor, batch, point_id="evaluate")

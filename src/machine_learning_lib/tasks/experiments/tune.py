"""Seeded, in-memory Optuna studies over the YAML list-valued search space."""

from math import prod

from pydantic import Field, PositiveInt

from ... import register
from ...contracts import Task
from ...types import TaskResult
from ..context import LocalTaskContext
from .options import Choices, ExperimentOptions, Parameter, check_choices
from .search import ExperimentRunner, parameter_point


class TuneOptions(ExperimentOptions):
    trials: PositiveInt
    search: dict[Parameter, Choices] = Field(min_length=1)

    def check_recipe(self, template, registry):
        check_choices(template, registry, self.search)
        size = prod(map(len, self.search.values()))
        if self.trials > size:
            raise ValueError(f"Requested {self.trials} trials for only {size} distinct points")


@register.task("tune", dependency="optuna")
class TuneTask(Task):
    options_schema = TuneOptions

    def run(self, ctx: LocalTaskContext) -> TaskResult:
        import optuna

        params = ctx.options.parameters
        policy = ctx.request.trainer
        grid = params["search"]
        runner = ExperimentRunner(ctx)
        study = optuna.create_study(
            direction="minimize" if policy.direction == "min" else "maximize",
            sampler=optuna.samplers.GridSampler(grid, seed=policy.seed),
        )

        def objective(trial):
            values = {
                path: trial.suggest_categorical(path, choices) for path, choices in grid.items()
            }
            point = runner.run_candidate(
                parameter_point(ctx, values),
                f"trial_{trial.number}",
                trial=trial.number,
                **values,
            )
            return point.validation[policy.optimize]

        study.optimize(objective, n_trials=params["trials"])
        # Optuna knows only the primary direction. The runner also applies tie-breaks.
        if len(runner.points) != params["trials"]:
            raise ValueError("Expected all planned trials to complete")
        return runner.evaluate_selected_candidate("trials")

"""Vary one estimator parameter independently of the original recipe."""

from ... import register
from ...contracts import Task
from ...types import TaskResult
from ..context import LocalTaskContext
from .options import Choices, ExperimentOptions, Parameter, check_choices
from .search import ExperimentRunner, parameter_point


class ValidationCurvesOptions(ExperimentOptions):
    parameter: Parameter
    values: Choices

    def check_recipe(self, template, registry):
        check_choices(template, registry, {self.parameter: self.values})


@register.task("validation_curves")
class ValidationCurvesTask(Task):
    options_schema = ValidationCurvesOptions

    def run(self, ctx: LocalTaskContext) -> TaskResult:
        params = ctx.options.parameters
        path = params["parameter"]
        runner = ExperimentRunner(ctx)
        for index, value in enumerate(params["values"]):
            candidate = parameter_point(ctx, {path: value})
            runner.run_candidate(candidate, f"point_{index}", parameter=path, value=value)
        return runner.evaluate_selected_candidate("curve")

"""Resolve just the selected experiment and the referenced CV split policy."""

from dataclasses import replace
from typing import Annotated, ClassVar, Literal

from pydantic import Field, StringConstraints

from ...config._schema import CrossValidation, Outputs, Schema, Template
from ...config._yaml import Document
from ...registry import Entry, Registry
from ...types import TaskOptions

Parameter = Annotated[
    str, StringConstraints(pattern=r"^pipeline\.estimator\.parameters\.[a-zA-Z_]\w*$")
]
Choice = int | float | str | bool | None
Choices = Annotated[list[Choice], Field(min_length=1)]


class TaskSettings(Schema):
    """An opt-in options_schema for tasks that read typed fields from ctx.options."""

    log_to_leaderboard: bool | None = None
    supports_segments: ClassVar[bool] = True
    score_on: Literal["test", "validation"] = "test"
    outputs: Outputs = Field(default_factory=Outputs)

    def check_recipe(self, template: Template, registry: Registry) -> None:
        """Check task-specific constraints before dispatch."""


class ExperimentOptions(TaskSettings):
    cv: Literal["cross_validation"]
    score_on: Literal["test"] = "test"


def uses_task_settings(entry: Entry) -> bool:
    """Typed tasks receive settings through the context, not constructor kwargs."""
    schema = getattr(entry.symbol, "options_schema", None)
    return isinstance(schema, type) and issubclass(schema, TaskSettings)


def checked_parameters(entry: Entry, problem: str, baseline, updates: dict) -> dict:
    values = {**baseline, **{path.rsplit(".", 1)[1]: v for path, v in updates.items()}}
    params = entry.validate(values)
    entry.symbol.validate_parameters(problem, params)
    return params


def check_choices(template: Template, registry: Registry, search: dict) -> None:
    estimator = template.pipeline.estimator
    entry = registry.lookup("estimator", estimator.name, problem=template.problem)
    for path, choices in search.items():
        if len(set(choices)) != len(choices):
            raise ValueError(f"Expected distinct values for {path}")
        for value in choices:
            checked_parameters(entry, template.problem, estimator.parameters, {path: value})


def resolve_experiment_options(document: Document, entry: Entry, registry: Registry) -> TaskOptions:
    """Call after selecting the decorated task entry, before constructing a request."""
    key = f"tasks.{entry.name}"
    options = document.validate(entry.symbol.options_schema, key=key)
    template = document.validate(Template)
    params = options.model_dump(exclude={"outputs", "score_on", "log_to_leaderboard"})
    if isinstance(options, ExperimentOptions):
        # Only borrow split settings. Unselected CV outputs need not be resolvable.
        policy = template.tasks.get(options.cv, {}).copy()
        policy.pop("outputs", None)
        source = replace(document, data={"tasks": {options.cv: policy}})
        cv = source.validate(CrossValidation, key=f"tasks.{options.cv}")
        params.update(cv.model_dump(include={"folds", "splitter", "gap_days"}))
    outputs = options.outputs.model_dump(exclude_unset=True)
    if options.outputs.feature_importance:
        outputs["feature_importance"] = options.outputs.feature_importance.model_dump()
    if not options.supports_segments:
        if outputs.get("segments"):
            raise document.error(key + ".outputs.segments", True, "Task has no segment report")
    elif template.evaluation.segments:
        outputs.setdefault("segments", True)
    elif outputs.get("segments"):
        raise document.error(key + ".outputs.segments", True, "Declare evaluation.segments")
    try:
        options.check_recipe(template, registry)
    except ValueError as exc:
        raise document.error(key, params, str(exc)) from exc
    return TaskOptions(score_on=options.score_on, outputs=outputs, parameters=params)

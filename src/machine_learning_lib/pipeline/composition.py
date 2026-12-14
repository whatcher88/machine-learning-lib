"""Describe direct objects for the existing recipe codec, without resolving a catalog."""

from collections.abc import Sequence
from dataclasses import replace
from inspect import signature

from .. import register
from ..contracts import Calibrator, Estimator, FittedStage, Postprocessor
from ..registry._validation import parameters
from ..types import ComponentSpec, PipelineSpec, PreprocessorSpec
from .columns import ColumnGroup


def _describe(stage) -> ComponentSpec:
    cls = type(stage)
    declaration = register.declaration(cls)
    if declaration is None or not cls.__module__.startswith("machine_learning_lib."):
        # A local component can have arbitrary constructor inputs. Never try to
        # infer its state or persist it as a built-in, even for a subclass.
        return ComponentSpec(cls.__name__)
    # Built-ins store constructor values under their parameter names. Grouped
    # stages keep their complete settings together in a policy mapping.
    values = getattr(stage, "policy", None)
    if values is None:
        values = {name: getattr(stage, name) for name in signature(cls).parameters}
    return ComponentSpec(declaration.name, parameters(cls, values))


def archive_recipe(spec: PipelineSpec, steps: tuple[Postprocessor, ...]) -> PipelineSpec:
    """Stateless built-ins are reconstructed entirely from their current parameters.

    Learned stages retain the fitting policy bound to their stored state. Project
    classes keep their registered name and the project's explicit configuration.
    """
    postprocessors = tuple(
        _describe(step)
        if not isinstance(step, FittedStage)
        and type(step).__module__.startswith("machine_learning_lib.")
        else recorded
        for recorded, step in zip(spec.postprocessors, steps, strict=True)
    )
    return replace(spec, postprocessors=postprocessors)


def describe(
    problem: str,
    estimator: Estimator,
    groups: tuple[ColumnGroup, ...],
    calibrator: Calibrator | None,
    postprocessors: tuple[Postprocessor, ...],
    *,
    classes: Sequence[int | str],
    positive_class: int | str | None,
    units: str | None,
    scale: str,
    inference_context: Sequence[str],
) -> PipelineSpec:
    if not isinstance(estimator, Estimator):
        raise TypeError("Expected an Estimator instance")
    if calibrator is not None and not isinstance(calibrator, Calibrator):
        raise TypeError("Expected a Calibrator instance")
    if not all(isinstance(step, Postprocessor) for step in postprocessors):
        raise TypeError("Expected Postprocessor instances")
    if isinstance(classes, str) or isinstance(inference_context, str):
        raise TypeError("Expected sequences of classes and inference context fields")
    if problem != "binary" and positive_class is not None:
        raise ValueError("Only binary pipelines accept a positive class")
    if problem == "regression" and classes:
        raise ValueError("Regression does not use class labels")
    if len(set(inference_context)) != len(inference_context):
        raise ValueError("Expected distinct inference context fields")
    item = _describe(estimator)
    if type(estimator).__module__.startswith("machine_learning_lib."):
        estimator.validate_parameters(problem, item.parameters)
    return PipelineSpec(
        estimator=item,
        preprocessors=tuple(
            PreprocessorSpec(group.columns, tuple(map(_describe, group.steps))) for group in groups
        ),
        calibration=_describe(calibrator) if calibrator is not None else None,
        postprocessors=tuple(map(_describe, postprocessors)),
        classes=tuple(classes),
        positive_class=positive_class,
        units=units,
        scale=scale,
        inference_context=tuple(inference_context),
    )

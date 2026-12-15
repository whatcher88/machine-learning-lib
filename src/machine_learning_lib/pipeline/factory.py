"""Build and restore the same registered components using one project catalog."""

from collections.abc import Mapping
from typing import Any

from ..contracts import Estimator, FittedStage, Postprocessor
from ..registry import Registry
from ..types import ModelReader, PipelineSpec
from .base import Pipeline
from .columns import ColumnGroup
from .problems import problem_type


def components(spec: PipelineSpec):
    yield "estimator", "estimator", spec.estimator
    for i, group in enumerate(spec.preprocessors):
        for j, step in enumerate(group.steps):
            yield f"preprocessors/{i}/{j}", "preprocessor", step
    if spec.calibration is not None:
        yield "calibration", "calibrator", spec.calibration
    for i, step in enumerate(spec.postprocessors):
        yield f"postprocessors/{i}", "postprocessor", step


def _resolve(spec, registry, estimators, postprocessors, problem):
    catalog = registry or Registry()
    # Explicit class maps support existing low-level callers and isolated adapter tests.
    overrides = {"estimator": estimators or {}, "postprocessor": postprocessors or {}}
    classes = {}
    for key, kind, item in components(spec):
        implementation = overrides.get(kind, {}).get(item.name)
        if implementation is None:
            name = catalog.estimator_name(item.name, problem) if kind == "estimator" else item.name
            implementation = catalog.lookup(kind, name).symbol
        classes[key] = implementation
    return classes


def _construct(
    spec: PipelineSpec,
    problem: str | None,
    classes: dict[str, type],
    reader: ModelReader | None = None,
) -> Pipeline:
    from .state import StageReader

    caps = classes["estimator"].capabilities
    if problem is None:
        if len(caps.problems) != 1:
            raise ValueError("Specify the problem for a multi-problem estimator")
        (problem,) = caps.problems
    definition = problem_type(problem).from_spec(spec)
    definition.check_estimator(caps, calibration=classes.get("calibration", False))
    instances: dict[str, Any] = {}
    for key, _, item in components(spec):
        cls = classes[key]
        if reader is not None and key == "estimator":
            instances[key] = cls.load(reader)
        else:
            instances[key] = cls(**item.parameters)
            if reader is not None and isinstance(instances[key], FittedStage):
                instances[key].restore(StageReader(reader, key))
    groups = tuple(
        ColumnGroup(
            group.columns,
            tuple(instances[f"preprocessors/{i}/{j}"] for j in range(len(group.steps))),
        )
        for i, group in enumerate(spec.preprocessors)
    )
    return Pipeline._from_spec(
        definition,
        spec,
        preprocessors=groups,
        estimator=instances["estimator"],
        calibrator=instances.get("calibration"),
        postprocessors=tuple(
            instances[f"postprocessors/{i}"] for i in range(len(spec.postprocessors))
        ),
    )


def build_pipeline(
    spec: PipelineSpec,
    *,
    problem: str | None = None,
    registry: Registry | None = None,
    estimators: Mapping[str, type[Estimator]] | None = None,
    postprocessors: Mapping[str, type[Postprocessor]] | None = None,
) -> Pipeline:
    return _construct(spec, problem, _resolve(spec, registry, estimators, postprocessors, problem))


def load_pipeline(
    reader: ModelReader,
    *,
    registry: Registry | None = None,
    estimators: Mapping[str, type[Estimator]] | None = None,
    postprocessors: Mapping[str, type[Postprocessor]] | None = None,
) -> Pipeline:
    from .state import read_state, restore_schema, verify_components

    state, spec = read_state(reader)
    classes = _resolve(spec, registry, estimators, postprocessors, state["problem"])
    verify_components(state, spec, classes, reader)
    pipeline = _construct(spec, state["problem"], classes, reader)
    restore_schema(pipeline, state)
    return pipeline

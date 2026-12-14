"""Build and restore the same registered components using one project catalog."""

from collections.abc import Mapping
from typing import Any

from ..contracts import Calibrator, Estimator, FittedStage, Postprocessor
from ..registry import Registry
from ..types import Capabilities, ModelReader, PipelineSpec
from .base import BasePipeline
from .binary import BinaryPipeline
from .columns import ColumnGroup
from .multiclass import MulticlassPipeline
from .regression import RegressionPipeline

_PIPELINES = {cls.problem: cls for cls in (BinaryPipeline, MulticlassPipeline, RegressionPipeline)}


def problem_type(problem: str) -> type[BasePipeline]:
    if problem not in _PIPELINES:
        raise ValueError(f"Unknown pipeline problem {problem!r}")
    return _PIPELINES[problem]


def pipeline_class(
    problem: str,
    capabilities: Capabilities,
    *,
    calibration: bool | type[Calibrator] = False,
) -> type[BasePipeline]:
    cls = problem_type(problem)
    cls.check_estimator(capabilities, calibration=calibration)
    return cls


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
) -> BasePipeline:
    from .state import StageReader

    caps = classes["estimator"].capabilities
    if problem is None:
        if len(caps.problems) != 1:
            raise ValueError("Specify the problem for a multi-problem estimator")
        (problem,) = caps.problems
    pipeline = pipeline_class(problem, caps, calibration=classes.get("calibration", False))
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
    return pipeline(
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
) -> BasePipeline:
    return _construct(spec, problem, _resolve(spec, registry, estimators, postprocessors, problem))


def load_pipeline(
    reader: ModelReader,
    *,
    registry: Registry | None = None,
    estimators: Mapping[str, type[Estimator]] | None = None,
    postprocessors: Mapping[str, type[Postprocessor]] | None = None,
) -> BasePipeline:
    from .state import read_state, restore_schema, verify_components

    state, spec = read_state(reader)
    classes = _resolve(spec, registry, estimators, postprocessors, state["problem"])
    verify_components(state, spec, classes, reader)
    pipeline = _construct(spec, state["problem"], classes, reader)
    restore_schema(pipeline, state)
    return pipeline

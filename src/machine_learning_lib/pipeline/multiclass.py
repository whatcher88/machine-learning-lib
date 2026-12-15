"""Compatibility constructor for recipes written before problem composition."""

from ..types import PipelineSpec
from .base import Pipeline
from .problems import MulticlassClassification


def MulticlassPipeline(spec: PipelineSpec | None = None, *, classes=(), **stages) -> Pipeline:
    """Prefer Pipeline(problem=MulticlassClassification(...), ...)."""
    if spec is not None:
        return Pipeline._from_spec(MulticlassClassification.from_spec(spec), spec, **stages)
    return Pipeline(problem=MulticlassClassification(classes=classes), **stages)

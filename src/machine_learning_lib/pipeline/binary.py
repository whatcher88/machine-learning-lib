"""Compatibility constructor for recipes written before problem composition."""

from ..types import PipelineSpec
from .base import Pipeline
from .problems import BinaryClassification


def BinaryPipeline(
    spec: PipelineSpec | None = None, *, positive_class=1, classes=(), **stages
) -> Pipeline:
    """Prefer Pipeline(problem=BinaryClassification(...), ...)."""
    if spec is not None:
        return Pipeline._from_spec(BinaryClassification.from_spec(spec), spec, **stages)
    return Pipeline(
        problem=BinaryClassification(
            positive_class=1 if positive_class is None else positive_class, classes=classes
        ),
        **stages,
    )

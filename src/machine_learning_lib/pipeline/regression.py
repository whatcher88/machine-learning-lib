"""Compatibility constructor for recipes written before problem composition."""

from ..types import PipelineSpec
from .base import Pipeline
from .problems import Regression


def RegressionPipeline(
    spec: PipelineSpec | None = None, *, units=None, scale="original", **stages
) -> Pipeline:
    """Prefer Pipeline(problem=Regression(...), ...)."""
    if spec is not None:
        return Pipeline._from_spec(Regression.from_spec(spec), spec, **stages)
    return Pipeline(problem=Regression(units=units, scale=scale), **stages)

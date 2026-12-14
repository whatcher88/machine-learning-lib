"""Single-output regression on a numeric target."""

from pandas import Series

from ..types import FitContext, validate_numeric_target
from .base import BasePipeline


class RegressionPipeline(BasePipeline):
    problem = "regression"
    target_kind = "numeric"
    label_sources = frozenset({"column"})
    required_output = "value"

    def _fit_context(self, target: Series, context: FitContext) -> FitContext:
        if (
            context.class_mapping
            or context.positive_class is not None
            or self.spec.classes
            or self.spec.positive_class is not None
        ):
            raise ValueError("Regression does not use class labels or a positive class")
        validate_numeric_target(target)
        return context

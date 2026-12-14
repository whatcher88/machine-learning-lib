"""Binary classification with a named positive class."""

from dataclasses import replace

from pandas import DataFrame, Series

from ..types import FitContext
from .base import BasePipeline


class BinaryPipeline(BasePipeline):
    problem = "binary"
    target_kind = "class"
    label_sources = frozenset({"condition", "column"})
    required_output = "probability"
    supports_calibration = True

    def _fit_context(self, target: Series, context: FitContext) -> FitContext:
        positive = context.positive_class
        if positive is None:
            positive = self.spec.positive_class if self.spec.positive_class is not None else 1
        classes = self.spec.classes or tuple(sorted(target.unique().tolist()))
        if len(classes) != 2 or set(classes) != set(target) or positive not in classes:
            raise ValueError("Expected two training classes including the positive class")
        return replace(
            context,
            positive_class=positive,
            class_mapping={label: i for i, label in enumerate(classes)},
        )

    def predict_proba(self, X: DataFrame, *, context: DataFrame | None = None) -> Series:
        return self.predict(X, context=context).probability

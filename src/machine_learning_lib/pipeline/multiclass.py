"""Classification with an explicit, ordered probability axis."""

from dataclasses import replace

from pandas import DataFrame, Series

from ..types import FitContext
from .base import BasePipeline


class MulticlassPipeline(BasePipeline):
    problem = "multiclass"
    target_kind = "class"
    label_sources = frozenset({"column"})
    required_output = "probabilities"

    def _fit_context(self, target: Series, context: FitContext) -> FitContext:
        classes = self.spec.classes or tuple(sorted(target.unique().tolist()))
        if (
            len(set(classes)) < 3
            or len(classes) != len(set(classes))
            or set(classes) != set(target)
        ):
            raise ValueError(
                "Expected all declared training classes exactly once in the class order"
            )
        if context.positive_class is not None or self.spec.positive_class is not None:
            raise ValueError("Multiclass does not use a positive class")
        return replace(context, class_mapping={label: i for i, label in enumerate(classes)})

    def predict_proba(self, X: DataFrame, *, context: DataFrame | None = None) -> DataFrame:
        return self.predict(X, context=context).probabilities

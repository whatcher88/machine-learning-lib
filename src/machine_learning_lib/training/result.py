"""A fitted model and its per-fit measurements."""

from typing import Generic, TypeVar

from pandas import DataFrame

from ..pipeline import BasePipeline
from ..types import Diagnostics

P = TypeVar("P", bound=BasePipeline)


class FitResult(dict[str, object], Generic[P]):
    """Keep the diagnostics mapping interface used by existing project trainers."""

    def __init__(self, pipeline: P, diagnostics: Diagnostics, duration_seconds: float):
        super().__init__(diagnostics)
        self.pipeline = pipeline
        self.duration_seconds = duration_seconds
        self.best_iteration = pipeline.estimator.best_iteration

    @property
    def diagnostics(self) -> Diagnostics:
        return self

    @property
    def sampling(self) -> dict | None:
        value = self.get("sampling")
        return value if isinstance(value, dict) else None

    @property
    def history(self) -> DataFrame | None:
        value = self.get("training_history")
        return value if isinstance(value, DataFrame) else None

    @property
    def feature_importance(self) -> DataFrame | None:
        value = self.get("feature_importance")
        return value if isinstance(value, DataFrame) else None

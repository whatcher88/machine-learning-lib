"""Interface for a trainable estimator and its fitted state."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar, Self

from ..types import (
    Batch,
    Capabilities,
    FeatureImportance,
    FeatureSchema,
    FitContext,
    ModelReader,
    ModelWriter,
    Predictions,
    PredictionSchema,
    TrainingHistory,
)


class Estimator(ABC):
    capabilities: ClassVar[Capabilities]
    # One-based index into training history when a held-out checkpoint was selected.
    best_iteration: int | None = None

    @classmethod
    def validate_parameters(cls, problem: str, parameters: Mapping[str, object]) -> None:
        """Check problem-specific options before fitting, without loading native libraries."""

    @abstractmethod
    def fit(self, batch: Batch, *, context: FitContext) -> Self: ...

    @abstractmethod
    def predict(self, batch: Batch) -> Predictions: ...

    def check_schema(self, inputs: FeatureSchema, outputs: PredictionSchema) -> None:
        """Verify metadata stored independently by a native estimator codec."""

    def training_history(self) -> TrainingHistory | None:
        return None

    def feature_importance(self) -> FeatureImportance | None:
        return None

    @abstractmethod
    def save(self, writer: ModelWriter) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, reader: ModelReader) -> Self: ...

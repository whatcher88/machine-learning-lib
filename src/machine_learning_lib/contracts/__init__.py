"""Interfaces shared by component authors and local execution."""

import json
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, Protocol, Self

from pandas import DataFrame, Series

from ..types import (
    Batch,
    Capabilities,
    DatasetSpec,
    Diagnostics,
    Direction,
    FeatureImportance,
    FeatureSchema,
    FitContext,
    ModelReader,
    ModelWriter,
    Predictions,
    PredictionSchema,
    Report,
    ResolvedRequest,
    RunResult,
    TaskOptions,
    TaskResult,
    TrainingData,
    TrainingHistory,
)

if TYPE_CHECKING:
    from ..pipeline import BasePipeline


class DatasetSource(ABC):
    @abstractmethod
    def read(self, spec: DatasetSpec) -> DataFrame: ...


class Estimator(ABC):
    capabilities: ClassVar[Capabilities]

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


class FittedStage(ABC):
    """Each stage has a private reader/writer. Override both methods for non-JSON state."""

    serializer_version: ClassVar[int] = 1
    state: object = None

    def save(self, writer: ModelWriter) -> None:
        writer.write_bytes("state.json", json.dumps(self.state, allow_nan=False).encode())

    def restore(self, reader: ModelReader) -> None:
        self.state = json.loads(reader.read_bytes("state.json"))


class Preprocessor(FittedStage):
    @abstractmethod
    def fit(self, X: DataFrame, y: Series) -> Self: ...

    @abstractmethod
    def transform(self, X: DataFrame) -> DataFrame: ...

    def source_columns(self, inputs: tuple[str, ...]) -> dict[str, str]:
        return {name: name for name in inputs}

    def vocabularies(self) -> dict[str, tuple[str, ...]]:
        return {}


class Calibrator(FittedStage):
    context_fields: ClassVar[tuple[str, ...]] = ()
    accepts_probability: ClassVar[bool] = False

    @abstractmethod
    def fit(self, scores: Series, y: Series) -> Self: ...

    @abstractmethod
    def transform(self, scores: Series) -> Series: ...


class Postprocessor(ABC):
    context_fields: ClassVar[tuple[str, ...]] = ()
    requires: ClassVar[set[str]]
    produces: ClassVar[set[str]]

    @abstractmethod
    def transform(self, predictions: Predictions, context: DataFrame | None) -> Predictions: ...


class LearnedPostprocessor(Postprocessor, FittedStage):
    observed_field: ClassVar[str | None] = None

    @abstractmethod
    def fit(
        self, predictions: Predictions, observed: Series, context: DataFrame | None
    ) -> Self: ...


class Evaluator(ABC):
    supports_sample_weight: ClassVar[bool] = False
    requires: ClassVar[set[str]]
    produces: ClassVar[dict[str, Direction]]

    @abstractmethod
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...


class Trainer(Protocol):
    def fit(
        self,
        pipeline: "BasePipeline",
        train: Batch,
        *,
        calibration: Batch | None = None,
        correction: Batch | None = None,
        stopping: Batch | None = None,
    ) -> Diagnostics: ...


class TaskContext(Protocol):
    options: TaskOptions
    trainer: Trainer

    def training_data(self) -> TrainingData: ...
    def new_pipeline(self) -> "BasePipeline": ...
    def scoring_data(self, split: str) -> Batch: ...
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...
    def collect_diagnostics(self, fit: Diagnostics, predictions: Predictions) -> Diagnostics: ...


class Task(ABC):
    @abstractmethod
    def run(self, ctx: TaskContext) -> TaskResult: ...


class ResultStore(Protocol):
    """Project-bound store. Model bytes are opaque to persistence."""

    def persist(
        self,
        run_id: str,
        request: ResolvedRequest,
        result: TaskResult,
        *,
        archive: bytes | None = None,
    ) -> RunResult: ...

    def get_run(self, run_id: str) -> RunResult: ...
    def read_archive(self, run_id: str) -> bytes: ...

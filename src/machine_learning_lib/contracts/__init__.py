"""Interfaces shared by component authors and local execution."""

from abc import ABC, abstractmethod
from typing import ClassVar, Protocol, Self

from pandas import DataFrame

from ..types import (
    Batch, Capabilities, Diagnostics, Direction, FeatureImportance, FitContext,
    ModelReader, ModelWriter, Pipeline, Predictions, Report, ResolvedRequest,
    RunResult, TaskOptions, TaskResult, TrainingData, TrainingHistory,
)


class Estimator(ABC):
    capabilities: ClassVar[Capabilities]

    @abstractmethod
    def fit(self, batch: Batch, *, context: FitContext) -> Self: ...

    @abstractmethod
    def predict(self, batch: Batch) -> Predictions: ...

    def training_history(self) -> TrainingHistory | None:
        return None

    def feature_importance(self) -> FeatureImportance | None:
        return None

    @abstractmethod
    def save(self, writer: ModelWriter) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, reader: ModelReader) -> Self: ...


class Postprocessor(ABC):
    requires: ClassVar[set[str]]
    produces: ClassVar[set[str]]

    @abstractmethod
    def transform(self, predictions: Predictions, context: DataFrame | None) -> Predictions: ...


class Evaluator(ABC):
    requires: ClassVar[set[str]]
    produces: ClassVar[dict[str, Direction]]

    @abstractmethod
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...


class Trainer(Protocol):
    def fit(
        self, pipeline: Pipeline, train: Batch, *,
        calibration: Batch | None = None, correction: Batch | None = None,
    ) -> Diagnostics: ...


class TaskContext(Protocol):
    options: TaskOptions
    trainer: Trainer

    def training_data(self) -> TrainingData: ...
    def new_pipeline(self) -> Pipeline: ...
    def scoring_data(self, split: str) -> Batch: ...
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...
    def collect_diagnostics(self, fit: Diagnostics, predictions: Predictions) -> Diagnostics: ...


class Task(ABC):
    @abstractmethod
    def run(self, ctx: TaskContext) -> TaskResult: ...


class ResultStore(Protocol):
    """Project-bound store. Model bytes are opaque to persistence."""

    def persist(
        self, run_id: str, request: ResolvedRequest, result: TaskResult, *,
        archive: bytes | None = None,
    ) -> RunResult: ...

    def get_run(self, run_id: str) -> RunResult: ...
    def read_archive(self, run_id: str) -> bytes: ...

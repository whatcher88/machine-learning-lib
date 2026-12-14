"""Trainer and task interfaces for a single execution."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Protocol

from ..types import Batch, Diagnostics, Predictions, Report, TaskOptions, TaskResult, TrainingData

if TYPE_CHECKING:
    from ..pipeline import BasePipeline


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
    def fit(self, data: TrainingData) -> tuple["BasePipeline", Diagnostics]: ...
    def scoring_data(self, split: str) -> Batch: ...
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...
    def collect_diagnostics(self, fit: Diagnostics, predictions: Predictions) -> Diagnostics: ...


class Task(ABC):
    @abstractmethod
    def run(self, ctx: TaskContext) -> TaskResult: ...

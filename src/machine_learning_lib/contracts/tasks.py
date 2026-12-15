"""Trainer and task interfaces for a single execution."""

from abc import ABC, abstractmethod
from inspect import signature
from typing import TYPE_CHECKING, Protocol

from ..types import Batch, Diagnostics, Predictions, Report, TaskOptions, TaskResult, TrainingData

if TYPE_CHECKING:
    from ..pipeline import Pipeline


class Trainer(Protocol):
    def fit(
        self,
        pipeline: "Pipeline",
        train_data: Batch,
        *,
        stopping_data: Batch | None = None,
        calibration_data: Batch | None = None,
        correction_data: Batch | None = None,
    ) -> Diagnostics: ...


def trainer_batches(fit, *, stopping, calibration, correction):
    """Honor the declared keyword convention of a registered project trainer."""
    parameters = signature(fit).parameters
    batches = {"stopping": stopping, "calibration": calibration, "correction": correction}
    if "train_data" in parameters or any(f"{name}_data" in parameters for name in batches):
        return {f"{name}_data": value for name, value in batches.items()}
    return batches


class TaskContext(Protocol):
    options: TaskOptions
    trainer: Trainer

    def training_data(self) -> TrainingData: ...
    def new_pipeline(self) -> "Pipeline": ...
    def fit(self, data: TrainingData) -> tuple["Pipeline", Diagnostics]: ...
    def scoring_data(self, split: str) -> Batch: ...
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...
    def collect_diagnostics(self, fit: Diagnostics, predictions: Predictions) -> Diagnostics: ...


class Task(ABC):
    @abstractmethod
    def run(self, ctx: TaskContext) -> TaskResult: ...

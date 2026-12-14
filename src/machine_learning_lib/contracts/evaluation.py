"""Inputs and named results for project evaluators."""

from abc import ABC, abstractmethod
from typing import ClassVar

from ..types import Batch, Direction, Predictions, Report


class Evaluator(ABC):
    supports_sample_weight: ClassVar[bool] = False
    requires: ClassVar[set[str]]
    produces: ClassVar[dict[str, Direction]]

    @abstractmethod
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...

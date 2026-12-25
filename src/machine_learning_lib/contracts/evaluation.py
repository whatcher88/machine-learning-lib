"""Inputs and named results for project evaluators."""

from abc import ABC, abstractmethod
from typing import ClassVar

from ..types import Batch, Direction, Predictions, Report


class Evaluator(ABC):
    supports_sample_weight: ClassVar[bool] = False
    requires: ClassVar[set[str]]
    # None is for a score that is shown but has no better side, such as a signed difference.
    produces: ClassVar[dict[str, Direction | None]]

    @abstractmethod
    def evaluate(self, batch: Batch, predictions: Predictions) -> Report: ...

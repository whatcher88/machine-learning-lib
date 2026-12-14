"""Column transforms, calibration and postprocessing stages."""

import json
from abc import ABC, abstractmethod
from typing import ClassVar, Self

from pandas import DataFrame, Series

from ..types import ModelReader, ModelWriter, Predictions, PredictionSchema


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

    def bind_output(self, schema: PredictionSchema) -> None:
        """Receive the fitted class axis and target metadata on fit and restore."""

    @abstractmethod
    def transform(self, predictions: Predictions, context: DataFrame | None) -> Predictions: ...


class LearnedPostprocessor(Postprocessor, FittedStage):
    observed_field: ClassVar[str | None] = None

    @abstractmethod
    def fit(
        self, predictions: Predictions, observed: Series, context: DataFrame | None
    ) -> Self: ...

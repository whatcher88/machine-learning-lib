"""Binary decisions on the final (possibly calibrated) probability."""

from typing import Annotated

from pandas import DataFrame
from pydantic import Field

from machine_learning_lib import Postprocessor, register
from machine_learning_lib.types import Predictions, PredictionSchema


@register.postprocessor("threshold")
class Threshold(Postprocessor):
    """Predict the fitted positive class at or above the inclusive cutoff."""

    requires = frozenset({"probability"})
    produces = frozenset({"label"})

    def __init__(self, cutoff: Annotated[float, Field(ge=0, le=1)] = 0.5):
        self.cutoff = cutoff

    @property
    def cutoff(self) -> float:
        return self._cutoff

    @cutoff.setter
    def cutoff(self, cutoff: float) -> None:
        if type(cutoff) not in (int, float) or not 0 <= cutoff <= 1:
            raise ValueError("Expected cutoff in [0, 1]")
        self._cutoff = cutoff

    def bind_output(self, schema: PredictionSchema) -> None:
        if schema.problem != "binary" or schema.positive_class not in schema.classes:
            raise ValueError("Threshold requires a binary positive class")
        self._positive = schema.positive_class
        (self._negative,) = (c for c in schema.classes if c != self._positive)

    def transform(self, predictions: Predictions, context: DataFrame | None) -> Predictions:
        labels = predictions.probability.ge(self.cutoff).map(
            {True: self._positive, False: self._negative}
        )
        return Predictions(predictions.fields.assign(label=labels), predictions.probabilities)

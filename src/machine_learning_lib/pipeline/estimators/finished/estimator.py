"""A forecast made outside the pipeline, scored and ranked like a trained model."""

import json
from typing import Self

import numpy as np
import pandas as pd

from machine_learning_lib import register
from machine_learning_lib.contracts import Estimator
from machine_learning_lib.types import (
    Batch,
    Capabilities,
    FeatureSchema,
    FitContext,
    ModelReader,
    ModelWriter,
    Predictions,
    PredictionSchema,
)


@register.estimator("finished_forecast")
class FinishedForecast(Estimator):
    """Return the only input column as the prediction. Fitting learns nothing from the rows."""

    capabilities = Capabilities(frozenset({"regression"}), frozenset({"value"}), 1)

    def __init__(self):
        self._column = None

    def fit(self, batch: Batch, *, context: FitContext) -> Self:
        if self._column is not None:
            raise RuntimeError("Expected a fresh estimator")
        names = context.schema.generated_names
        if len(names) != 1:
            raise ValueError(f"A finished forecast needs exactly one column, got {list(names)}")
        self._column = names[0]
        return self

    def predict(self, batch: Batch) -> Predictions:
        if self._column is None:
            raise RuntimeError("Estimator is not fitted")
        values = batch.X[self._column].to_numpy(dtype=float, na_value=np.nan)
        # An empty forecast must never score as if it said zero.
        missing = int((~np.isfinite(values) | (values < 0)).sum())
        if missing:
            raise ValueError(f"Found {missing} rows without a forecast of zero or more units")
        return Predictions(pd.DataFrame({"value": values}, index=batch.keys))

    def check_schema(self, inputs: FeatureSchema, outputs: PredictionSchema) -> None:
        if inputs.generated_names != (self._column,) or outputs.problem != "regression":
            raise ValueError("Finished forecast disagrees with pipeline schema")

    def save(self, writer: ModelWriter) -> None:
        if self._column is None:
            raise RuntimeError("Estimator is not fitted")
        writer.write_bytes("estimator.json", json.dumps({"column": self._column}).encode())

    @classmethod
    def load(cls, reader: ModelReader) -> Self:
        model = cls()
        model._column = json.loads(reader.read_bytes("estimator.json"))["column"]
        return model

"""Shared lifecycle for native CPU boosters with weighted inner validation."""

import json
from abc import abstractmethod
from dataclasses import asdict
from typing import Annotated, Self

import numpy as np
import pandas as pd
from pydantic import Field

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

from ._tabular import Layout, native_importance


class BoostingEstimator(Estimator):
    capabilities = Capabilities(
        frozenset({"binary", "multiclass", "regression"}),
        frozenset({"probability", "probabilities", "value"}),
        1,
        categorical=True,
        sample_weight=True,
        stopping=True,
        training_history=True,
        feature_importance=True,
    )
    importance_method: str
    importance_scale: str

    def __init__(
        self,
        iterations: Annotated[int, Field(gt=0)] = 100,
        depth: Annotated[int, Field(ge=1, le=16)] = 6,
        learning_rate: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 0.1,
    ):
        if (
            type(iterations) is not int or iterations < 1
            or type(depth) is not int or not 1 <= depth <= 16
            or type(learning_rate) not in (int, float)
            or learning_rate <= 0 or not np.isfinite(learning_rate)
        ):
            raise ValueError("Expected positive iterations and learning rate, depth in [1, 16]")
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self._model = None

    def fit(self, batch: Batch, *, context: FitContext) -> Self:
        if self._model is not None:
            raise RuntimeError("Expected a fresh estimator")
        self._layout = Layout.for_fit(batch, context)
        self._model, self._history = self._train(batch, context)
        return self

    @abstractmethod
    def _train(self, train: Batch, context: FitContext):
        """Return the selected native model and split -> metric -> values."""

    @abstractmethod
    def _predict(self, X: pd.DataFrame) -> np.ndarray: ...

    @abstractmethod
    def _importance(self) -> np.ndarray: ...

    @abstractmethod
    def _serialize(self) -> bytes: ...

    @abstractmethod
    def _deserialize(self, data: bytes): ...

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        """Dense numeric buffer for native APIs with explicit categorical slots."""
        frame = self._layout.encode(X)
        for name in self._layout.categorical:
            frame[name] = frame[name].where(frame[name] >= 0)
        return frame.to_numpy(dtype=float)

    def _check_fitted(self):
        if self._model is None:
            raise RuntimeError("Estimator is not fitted")

    def predict(self, batch: Batch) -> Predictions:
        self._check_fitted()
        return self._layout.predictions(self._predict(batch.X), batch.keys)

    def training_history(self) -> pd.DataFrame:
        self._check_fitted()
        return pd.DataFrame(
            [
                (step, split, metric, float(value))
                for split, metrics in self._history.items()
                for metric, values in metrics.items()
                for step, value in enumerate(values, start=1)
            ],
            columns=["step", "split", "metric", "value"],
        )

    def feature_importance(self) -> pd.DataFrame:
        self._check_fitted()
        return native_importance(
            self._layout.schema, self._importance(), self.importance_method, self.importance_scale
        )

    def check_schema(self, inputs: FeatureSchema, outputs: PredictionSchema) -> None:
        self._layout.check(inputs, outputs)

    def save(self, writer: ModelWriter) -> None:
        self._check_fitted()
        state = {
            "version": self.capabilities.serializer_version,
            "parameters": {
                "iterations": self.iterations,
                "depth": self.depth,
                "learning_rate": self.learning_rate,
            },
            "layout": asdict(self._layout),
            "history": self._history,
        }
        writer.write_bytes("estimator.json", json.dumps(state, allow_nan=False).encode())
        writer.write_bytes("booster.model", self._serialize())

    @classmethod
    def load(cls, reader: ModelReader) -> Self:
        state = json.loads(reader.read_bytes("estimator.json"))
        if state["version"] != cls.capabilities.serializer_version:
            raise ValueError("Unsupported booster serializer version")
        adapter = cls(**state["parameters"])
        adapter._layout = Layout.from_dict(state["layout"])
        adapter._history = state["history"]
        adapter._model = adapter._deserialize(reader.read_bytes("booster.model"))
        return adapter

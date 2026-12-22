"""Shared lifecycle for native CPU boosters with weighted inner validation."""

import json
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import asdict
from typing import Annotated, ClassVar, Literal, Self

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


def _capabilities(problems: set[str], fields: set[str]) -> Capabilities:
    return Capabilities(
        frozenset(problems),
        frozenset(fields),
        1,
        categorical=True,
        sample_weight=True,
        stopping=True,
        training_history=True,
        feature_importance=True,
    )


CLASSIFIER_CAPABILITIES = _capabilities({"binary", "multiclass"}, {"probability", "probabilities"})
REGRESSOR_CAPABILITIES = _capabilities({"regression"}, {"value"})
Iterations = Annotated[int, Field(gt=0)]
Depth = Annotated[int, Field(ge=1, le=16)]
LearningRate = Annotated[float, Field(gt=0, allow_inf_nan=False)]
EvalMetric = Literal["log_loss", "auc", "rmse", "mae"]


class BoostingEstimator(Estimator):
    """Shared lifecycle. Concrete adapters declare their own prediction contract."""

    importance_method: str
    importance_scale: str
    eval_metrics: ClassVar[dict[str, dict[str, str]]]

    def __init__(
        self,
        iterations: Iterations = 100,
        depth: Depth = 6,
        learning_rate: LearningRate = 0.1,
        eval_metric: EvalMetric | None = None,
    ):
        if (
            type(iterations) is not int
            or iterations < 1
            or type(depth) is not int
            or not 1 <= depth <= 16
            or type(learning_rate) not in (int, float)
            or learning_rate <= 0
            or not np.isfinite(learning_rate)
        ):
            raise ValueError("Expected positive iterations and learning rate, depth in [1, 16]")
        if eval_metric is not None and not any(
            eval_metric in metrics for metrics in self.eval_metrics.values()
        ):
            raise ValueError(f"Unsupported eval_metric {eval_metric!r} for {type(self).__name__}")
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.eval_metric = eval_metric
        self._model = None

    @classmethod
    def validate_parameters(cls, problem: str, parameters: Mapping[str, object]) -> None:
        cls.capabilities.fields_for(problem)
        metric = parameters.get("eval_metric")
        choices = cls.eval_metrics[problem]
        if metric is not None and metric not in choices:
            raise ValueError(f"Expected eval_metric for {problem} to be one of {sorted(choices)}")

    @property
    def _native_eval_metric(self) -> str | None:
        if self.eval_metric is None:
            return None
        return self.eval_metrics[self._layout.problem][self.eval_metric]

    def fit(self, batch: Batch, *, context: FitContext) -> Self:
        if self._model is not None:
            raise RuntimeError("Expected a fresh estimator")
        self.validate_parameters(context.problem, {"eval_metric": self.eval_metric})
        self._layout = Layout.for_fit(batch, context)
        if self.eval_metric == "auc":
            for split in (batch, context.stopping):
                if split is None:
                    continue
                labels = self._layout.target(split)
                if split.sample_weight is not None:
                    labels = labels[split.sample_weight.to_numpy() > 0]
                if len(np.unique(labels)) != 2:
                    raise ValueError("AUC requires both classes with positive weight in each split")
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

    def _saved_parameters(self) -> dict[str, object]:
        params = {
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
        }
        if self.eval_metric is not None:
            params["eval_metric"] = self.eval_metric
        return params

    def save(self, writer: ModelWriter) -> None:
        self._check_fitted()
        state = {
            "version": self.capabilities.serializer_version,
            "parameters": self._saved_parameters(),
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
        cls.validate_parameters(state["layout"]["problem"], state["parameters"])
        adapter = cls(**state["parameters"])
        adapter._layout = Layout.from_dict(state["layout"])
        adapter._history = state["history"]
        adapter._model = adapter._deserialize(reader.read_bytes("booster.model"))
        return adapter

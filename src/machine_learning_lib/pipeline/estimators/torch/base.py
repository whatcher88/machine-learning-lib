"""Fitting, tensor layout and portable weights for registered Torch networks."""

import inspect
import json
import sys
from abc import abstractmethod
from contextlib import contextmanager
from dataclasses import asdict
from io import BytesIO
from typing import Self

import numpy as np
import pandas as pd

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

from .._tabular import Layout

_FIELDS = {"binary": "probability", "multiclass": "probabilities", "regression": "value"}


@contextmanager
def _cpu_threads():
    import torch

    # macOS wheels for sklearn, Torch and boosters can each load a distinct libomp.
    # Restrict native parallel regions here and leave the caller's thread count intact.
    if sys.platform != "darwin":
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class TorchEstimator(Estimator):
    """Project subclasses declare a problem and implement build_network(schema).

    The network receives a float tensor in generated numeric/boolean order.
    If categorical features exist, a second long tensor follows in category order.
    Codes 0 and 1 mean missing and unseen. Training levels start at 2.
    """

    problem: str | None = None
    output = "logits"
    factory_version = 1

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        problems = frozenset([cls.problem]) if cls.problem else frozenset(_FIELDS)
        cls.capabilities = Capabilities(
            problems,
            frozenset(_FIELDS[p] for p in problems),
            1,
            sample_weight=True,
            categorical=True,
            stopping=True,
            training_history=True,
            separate_unknown=True,
        )

    def __init__(self):
        self._model = None

    @abstractmethod
    def build_network(self, schema: FeatureSchema):
        """Return a fresh nn.Module for this fitted feature layout."""

    def architecture(self) -> dict:
        """Override when constructor parameters are stored under different names."""
        return {name: getattr(self, name) for name in inspect.signature(type(self)).parameters}

    def _network_dimensions(self, schema: FeatureSchema) -> dict:
        """Match _inputs column order, reserved category IDs and the loss output shape."""
        return {
            "numeric_width": schema.numeric_width,
            "vocab_sizes": [
                len(schema.vocabularies[name]) + 2 for name in self._layout.categorical
            ],
            "outputs": len(self._layout.classes) if self._layout.problem == "multiclass" else 1,
        }

    def _inputs(self, X):
        import torch

        frame = self._layout.encode(X)
        names = list(self._layout.categorical)
        numeric = frame.drop(columns=names).to_numpy(dtype=np.float32)
        if not np.isfinite(numeric).all():
            raise ValueError("Impute nonfinite numeric features before fitting or predicting")
        values = (torch.tensor(numeric),)
        if names:
            # Layout maps unseen and null to -1. Recover nulls from the original columns.
            tokens = frame[names].to_numpy(dtype=np.int64) + 2
            tokens[X[names].isna().to_numpy()] = 0
            values += (torch.from_numpy(tokens),)
        return values

    def _forward(self, model, inputs):
        result = model(*inputs)
        count = len(inputs[0])
        if self._layout.problem == "multiclass":
            if result.shape != (count, len(self._layout.classes)):
                raise ValueError("Expected a network output column per class")
            return result
        if result.shape not in {(count,), (count, 1)}:
            raise ValueError("Expected one network output per row")
        return result.reshape(count)

    def fit(self, batch: Batch, *, context: FitContext) -> Self:
        import torch

        from ._training import train

        if self._model is not None:
            raise RuntimeError("Expected a fresh estimator")
        if context.problem not in self.capabilities.problems:
            raise ValueError("Unsupported network problem")
        device = context.device
        if (
            device not in {"cpu", "cuda", "mps"}
            or (device == "cuda" and not torch.cuda.is_available())
            or (device == "mps" and not torch.backends.mps.is_available())
        ):
            raise ValueError(f"Unavailable Torch device {device!r}")
        self._layout = Layout.for_fit(batch, context)
        self._batch_size = context.batch_size
        # Isolate initialization, shuffle order and dropout from the caller's RNG.
        devices = [] if device == "cpu" else [0]
        if device == "cuda":
            devices = [torch.cuda.current_device()]
        with (
            _cpu_threads(),
            torch.random.fork_rng(devices=devices, device_type=device if devices else "cuda"),
        ):
            torch.random.default_generator.manual_seed(context.seed)
            if devices:
                getattr(torch, device).manual_seed(context.seed)
            model = self.build_network(context.schema).to(device)
            self._history = train(self, model, batch, context)
        self._model = model.eval()
        return self

    def predict(self, batch: Batch) -> Predictions:
        import torch

        if self._model is None:
            raise RuntimeError("Estimator is not fitted")
        device = next(self._model.parameters()).device
        values = []
        with _cpu_threads(), torch.inference_mode():
            for start in range(0, len(batch.keys), self._batch_size):
                X = batch.X.iloc[start : start + self._batch_size]
                inputs = [x.to(device) for x in self._inputs(X)]
                result = self._forward(self._model, inputs)
                if self.output == "logits":
                    if self._layout.problem == "binary":
                        result = result.sigmoid()
                    elif self._layout.problem == "multiclass":
                        result = result.softmax(dim=1)
                values.append(result.cpu())
        return self._layout.predictions(torch.cat(values).numpy(), batch.keys)

    def training_history(self) -> pd.DataFrame:
        return pd.DataFrame(self._history, columns=["step", "split", "metric", "value"])

    def check_schema(self, inputs: FeatureSchema, outputs: PredictionSchema) -> None:
        self._layout.check(inputs, outputs)

    def save(self, writer: ModelWriter) -> None:
        import torch

        if self._model is None:
            raise RuntimeError("Estimator is not fitted")
        state = {
            "version": self.capabilities.serializer_version,
            "factory_version": self.factory_version,
            "layout": asdict(self._layout),
            "parameters": self.architecture(),
            "batch_size": self._batch_size,
            "output": self.output,
            "history": self._history,
        }
        writer.write_bytes("estimator.json", json.dumps(state, allow_nan=False).encode())
        stream = BytesIO()
        torch.save(self._model.state_dict(), stream)
        writer.write_bytes("weights.pt", stream.getvalue())

    @classmethod
    def load(cls, reader: ModelReader) -> Self:
        import torch

        state = json.loads(reader.read_bytes("estimator.json"))
        if (
            state["version"] != cls.capabilities.serializer_version
            or state["factory_version"] != cls.factory_version
            or state["output"] != cls.output
        ):
            raise ValueError("Incompatible Torch network version or output")
        adapter = cls(**state["parameters"])
        adapter._layout = Layout.from_dict(state["layout"])
        adapter._batch_size = state["batch_size"]
        adapter._history = state["history"]
        with torch.random.fork_rng(devices=[]):
            model = adapter.build_network(adapter._layout.schema)
        stream = BytesIO(reader.read_bytes("weights.pt"))
        model.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
        adapter._model = model.cpu().eval()
        return adapter

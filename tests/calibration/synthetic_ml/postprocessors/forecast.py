"""Two frozen linear predictors routed by a known input, packaged with the model."""

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from machine_learning_lib import Postprocessor, Predictions, register
from machine_learning_lib.contracts import FittedStage


@dataclass(frozen=True)
class LinearAsset:
    coefficient: float

    def predict(self, exposure):
        return exposure * self.coefficient


@register.postprocessor("frozen_forecast")
class FrozenForecast(Postprocessor, FittedStage):
    requires = frozenset({"probability"})
    produces = frozenset({"raw_units"})
    context_fields = ("route", "exposure")

    def __init__(self):
        self.assets = {"a": LinearAsset(2.0), "b": LinearAsset(4.0)}

    def transform(self, predictions, context):
        if (
            context is None
            or tuple(context) != self.context_fields
            or not context.index.equals(predictions.keys)
        ):
            raise ValueError("Expected aligned route and exposure fields")
        if not context.route.isin(self.assets).all():
            raise ValueError("Unknown asset route")
        if not np.isfinite(context.exposure).all() or not context.exposure.ge(0).all():
            raise ValueError("Expected finite nonnegative exposure")
        conditional = pd.Series(index=predictions.keys, dtype=float)
        for route, asset in self.assets.items():
            selected = context.route.eq(route)
            conditional.loc[selected] = asset.predict(context.exposure.loc[selected])
        raw = predictions.probability * conditional
        return Predictions(predictions.fields.assign(raw_units=raw))

    def save(self, writer):
        for route, asset in self.assets.items():
            writer.write_bytes(f"{route}.json", json.dumps(asdict(asset), allow_nan=False).encode())

    def restore(self, reader):
        self.assets = {
            route: LinearAsset(**json.loads(reader.read_bytes(f"{route}.json")))
            for route in ("a", "b")
        }

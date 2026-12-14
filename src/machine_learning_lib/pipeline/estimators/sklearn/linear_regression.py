"""Single-target least squares with keyed predictions and JSON fitted state."""

import json
from typing import Self

import numpy as np

from machine_learning_lib import register
from machine_learning_lib.types import (
    FitContext,
    ModelReader,
    ModelWriter,
)

from .base import SklearnEstimator


@register.estimator("linear_regression")
class LinearRegression(SklearnEstimator):
    problem = "regression"
    supports_sample_weight = True

    def __init__(self, fit_intercept: bool = True):
        if not isinstance(fit_intercept, bool):
            raise TypeError("fit_intercept must be a boolean")
        self.fit_intercept = fit_intercept
        super().__init__()

    def build_estimator(self, context: FitContext):
        from sklearn.linear_model import LinearRegression as Regressor

        return Regressor(fit_intercept=self.fit_intercept)

    def save(self, writer: ModelWriter) -> None:
        model = self._model
        if model is None:
            raise RuntimeError("Estimator is not fitted")
        state = {
            "version": self.capabilities.serializer_version,
            "fit_intercept": model.fit_intercept,
            "features": model.feature_names_in_.tolist(),
            "dtype": model.coef_.dtype.name,
            "coefficients": model.coef_.tolist(),
            "intercept": float(model.intercept_),
        }
        writer.write_bytes("estimator.json", json.dumps(state, allow_nan=False).encode())

    @classmethod
    def load(cls, reader: ModelReader) -> Self:
        from sklearn.linear_model import LinearRegression as Regressor

        state = json.loads(reader.read_bytes("estimator.json"))
        if state["version"] != cls.capabilities.serializer_version:
            raise ValueError("Unsupported linear regression serializer version")
        adapter = cls(fit_intercept=state["fit_intercept"])
        model = Regressor(fit_intercept=adapter.fit_intercept)
        model.feature_names_in_ = np.asarray(state["features"], dtype=object)
        model.n_features_in_ = len(model.feature_names_in_)
        model.coef_ = np.asarray(state["coefficients"], dtype=state["dtype"])
        if model.coef_.shape != (model.n_features_in_,) or model.coef_.dtype.kind != "f":
            raise ValueError("Invalid fitted linear regression state")
        model.intercept_ = model.coef_.dtype.type(state["intercept"])
        adapter._model = model
        return adapter

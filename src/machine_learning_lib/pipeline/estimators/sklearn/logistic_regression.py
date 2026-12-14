"""Built-in binary classifier. Import scikit-learn only when selected."""

import json
from math import isfinite
from typing import Annotated, Self

from pydantic import Field

from machine_learning_lib import register
from machine_learning_lib.types import (
    FitContext,
    ModelReader,
    ModelWriter,
)

from .base import SklearnEstimator


@register.estimator("logistic_regression")
class LogisticRegression(SklearnEstimator):
    problem = "binary"
    supports_sample_weight = True

    def __init__(self, C: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0):
        if isinstance(C, bool) or not isinstance(C, (int, float)) or not isfinite(C) or C <= 0:
            raise ValueError("C must be a finite positive number")
        self.C = C
        super().__init__()

    def build_estimator(self, context: FitContext):
        from sklearn.linear_model import LogisticRegression as Classifier

        return Classifier(C=self.C, random_state=context.seed)

    def save(self, writer: ModelWriter) -> None:
        """Write only the parameters and native fitted attributes needed for replay."""
        model = self._model
        if model is None:
            raise RuntimeError("Estimator is not fitted")
        state = {
            "version": self.capabilities.serializer_version,
            "C": model.C,
            "seed": model.random_state,
            "features": model.feature_names_in_.tolist(),
            "classes": model.classes_.tolist(),
            "class_mapping": list(self._class_mapping.items()),
            "positive_class": self._positive_class,
            "dtype": model.coef_.dtype.name,
            "coefficients": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
            "iterations": model.n_iter_.tolist(),
        }
        writer.write_bytes("estimator.json", json.dumps(state, allow_nan=False).encode())

    @classmethod
    def load(cls, reader: ModelReader) -> Self:
        import numpy as np
        from sklearn.linear_model import LogisticRegression as Classifier

        state = json.loads(reader.read_bytes("estimator.json"))
        if state["version"] != cls.capabilities.serializer_version:
            raise ValueError("Unsupported logistic regression serializer version")
        adapter = cls(C=state["C"])
        model = Classifier(C=adapter.C, random_state=state["seed"])
        model.feature_names_in_ = np.asarray(state["features"], dtype=object)
        model.n_features_in_ = len(model.feature_names_in_)
        model.classes_ = np.asarray(state["classes"])
        model.coef_ = np.asarray(state["coefficients"], dtype=state["dtype"])
        model.intercept_ = np.asarray(state["intercept"], dtype=state["dtype"])
        model.n_iter_ = np.asarray(state["iterations"], dtype=np.int32)
        adapter._positive_class = state["positive_class"]
        adapter._class_mapping = dict(state["class_mapping"])
        if (
            len(model.classes_) != 2
            or set(model.classes_) != set(adapter._class_mapping)
            or adapter._positive_class not in adapter._class_mapping
            or model.coef_.shape != (1, model.n_features_in_)
            or model.intercept_.shape != (1,)
        ):
            raise ValueError("Invalid fitted binary logistic regression state")
        adapter._model = model
        return adapter

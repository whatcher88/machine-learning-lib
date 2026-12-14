"""Built-in binary classifier. Import scikit-learn only when selected."""

import json
from math import isfinite
from typing import Self

from pandas import DataFrame

from machine_learning_lib import register
from machine_learning_lib.contracts import Estimator
from machine_learning_lib.types import (
    Batch, Capabilities, FitContext, ModelReader, ModelWriter, Predictions,
)


@register.estimator("logistic_regression")
class LogisticRegression(Estimator):
    capabilities = Capabilities(
        problems=frozenset({"binary"}),
        prediction_fields=frozenset({"probability"}),
        serializer_version=1,
        sample_weight=True,
    )

    def __init__(self, C: float = 1.0):
        if isinstance(C, bool) or not isinstance(C, (int, float)) or not isfinite(C) or C <= 0:
            raise ValueError("C must be a finite positive number")
        self.C = C
        self._model = None

    def fit(self, batch: Batch, *, context: FitContext) -> Self:
        from sklearn.linear_model import LogisticRegression as Classifier

        if self._model is not None:
            raise RuntimeError("Expected a fresh estimator")
        if context.problem != "binary" or context.stopping is not None:
            raise ValueError("Logistic regression supports binary fits without stopping rows")
        if not all(isinstance(name, str) for name in batch.X.columns):
            raise ValueError("Expected string feature names")
        if tuple(batch.X.columns) != context.schema.generated_names:
            raise ValueError("Training features must match the fit schema")
        if batch.y is None or batch.y.isna().any():
            raise ValueError("Expected a non-null target for every training row")
        if set(batch.y.unique()) != set(context.class_mapping) or len(context.class_mapping) != 2:
            raise ValueError("Expected two target classes matching the class mapping")
        if context.positive_class not in context.class_mapping:
            raise ValueError("Positive class missing from training targets")

        model = Classifier(C=self.C, random_state=context.seed)
        model.fit(batch.X, batch.y, sample_weight=batch.sample_weight)
        self._model = model
        self._positive_class = context.positive_class
        self._class_mapping = dict(context.class_mapping)
        return self

    def predict(self, batch: Batch) -> Predictions:
        if self._model is None:
            raise RuntimeError("Estimator is not fitted")
        column = self._model.classes_.tolist().index(self._positive_class)
        probability = self._model.predict_proba(batch.X)[:, column]
        return Predictions(DataFrame({"probability": probability}, index=batch.keys))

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

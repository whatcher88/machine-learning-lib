"""Normalize native scikit-learn models behind the estimator contract."""

from abc import abstractmethod
from io import BytesIO
from typing import Self

import numpy as np
from pandas import DataFrame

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


class SklearnEstimator(Estimator):
    """Subclasses declare a problem and construct a fresh native estimator per fit."""

    problem: str
    supports_sample_weight = False
    importance_method: str | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "capabilities" not in cls.__dict__ and hasattr(cls, "problem"):
            output = {"binary": "probability", "regression": "value", "multiclass": "probabilities"}
            cls.capabilities = Capabilities(
                frozenset({cls.problem}),
                frozenset({output[cls.problem]}),
                1,
                sample_weight=cls.supports_sample_weight,
                feature_importance=cls.importance_method is not None,
            )

    def __init__(self):
        self._model = None

    @abstractmethod
    def build_estimator(self, context: FitContext): ...

    def fit(self, batch: Batch, *, context: FitContext) -> Self:
        if self._model is not None:
            raise RuntimeError("Expected a fresh estimator")
        if context.problem != self.problem or context.stopping is not None:
            raise ValueError(f"Expected {self.problem} fit without stopping rows")
        if not all(isinstance(name, str) for name in batch.X.columns):
            raise ValueError("Expected string feature names")
        if tuple(batch.X) != context.schema.generated_names:
            raise ValueError("Training features must match the fit schema")
        if batch.y is None or batch.y.isna().any():
            raise ValueError("Expected a non-null target for every training row")
        if self.problem != "regression" and set(batch.y) != set(context.class_mapping):
            raise ValueError("Expected training classes matching the class mapping")
        if self.problem == "binary" and (
            len(context.class_mapping) != 2 or context.positive_class not in context.class_mapping
        ):
            raise ValueError("Expected two classes including the positive class")
        options = {}
        if batch.sample_weight is not None:
            if not self.capabilities.sample_weight:
                raise ValueError("Estimator does not support sample weights")
            options["sample_weight"] = batch.sample_weight
        model = self.build_estimator(context)
        model.fit(batch.X, batch.y, **options)
        self._model = model
        self._schema = context.schema
        self._positive_class = context.positive_class
        self._class_mapping = dict(context.class_mapping)
        return self

    def feature_importance(self) -> DataFrame | None:
        if self.importance_method is None:
            return None
        if self._model is None:
            raise RuntimeError("Estimator is not fitted")
        names = self._schema.generated_names
        values = np.asarray(self._model.feature_importances_, dtype=float)
        if values.shape != (len(names),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite importance per transformed feature")
        return DataFrame(
            {
                "feature": names,
                "source_feature": [self._schema.source_columns[name] for name in names],
                "method": self.importance_method,
                "scale": "normalized"
                if self.importance_method == "impurity_decrease"
                else "native",
                "value": values,
            }
        )

    def predict(self, batch: Batch) -> Predictions:
        if self._model is None:
            raise RuntimeError("Estimator is not fitted")
        if self.problem == "regression":
            values = self._model.predict(batch.X)
            return Predictions(DataFrame({"value": values}, index=batch.keys))
        classes = self._model.classes_.tolist()
        matrix = DataFrame(self._model.predict_proba(batch.X), columns=classes, index=batch.keys)
        if self.problem == "binary":
            return Predictions(matrix[[self._positive_class]].set_axis(["probability"], axis=1))
        return Predictions(DataFrame(index=batch.keys), matrix[list(self._class_mapping)])

    def check_schema(self, inputs: FeatureSchema, outputs: PredictionSchema) -> None:
        if tuple(self._model.feature_names_in_) != inputs.generated_names:
            raise ValueError("Estimator features disagree with pipeline schema")
        if self.problem != "regression" and (
            tuple(self._class_mapping) != outputs.classes
            or self._positive_class != outputs.positive_class
        ):
            raise ValueError("Estimator classes disagree with pipeline schema")

    def save(self, writer: ModelWriter) -> None:
        """General project adapters use joblib. Built-ins provide smaller native codecs."""
        import joblib

        if self._model is None:
            raise RuntimeError("Estimator is not fitted")
        stream = BytesIO()
        joblib.dump(self, stream)
        writer.write_bytes("estimator.joblib", stream.getvalue())

    @classmethod
    def load(cls, reader: ModelReader) -> Self:
        # Joblib can execute Python. Only the trusted archive path may invoke this codec.
        from machine_learning_lib.artifacts.archive import _VerifiedArchive

        if not isinstance(reader, _VerifiedArchive):
            raise TypeError("The joblib codec requires a verified archive")
        import joblib

        adapter = joblib.load(BytesIO(reader.read_bytes("estimator.joblib")))
        if type(adapter) is not cls:
            raise ValueError("Unexpected estimator implementation")
        return adapter

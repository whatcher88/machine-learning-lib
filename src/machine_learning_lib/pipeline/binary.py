"""Binary prediction with ordered, fixed postprocessors from the project catalog."""

import json
from collections.abc import Mapping
from copy import deepcopy

from pandas import DataFrame, Series

from ..contracts import Estimator, Postprocessor
from ..types import (
    Batch, ComponentSpec, FitContext, ModelReader, ModelWriter, PipelineSpec, Predictions,
)
from .estimators.sklearn import LogisticRegression


def _implementation(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


class BinaryPipeline:
    def __init__(
        self, estimator: Estimator, postprocessors: tuple[Postprocessor, ...], spec: PipelineSpec,
    ):
        fields = estimator.capabilities.prediction_fields
        if "binary" not in estimator.capabilities.problems or "probability" not in fields:
            raise ValueError("Expected an estimator producing binary probabilities")
        for step in postprocessors:
            if missing := step.requires - fields:
                raise ValueError(f"Missing postprocessor inputs: {sorted(missing)}")
            if duplicates := step.produces & fields:
                raise ValueError(f"Postprocessor would overwrite fields: {sorted(duplicates)}")
            fields = fields | step.produces

        self.estimator = estimator
        self.postprocessors = postprocessors
        # ComponentSpec is frozen, but a caller may reuse its parameter dict for another fit.
        self._estimator_spec = _component(spec.estimator, estimator)
        self._step_specs = [
            _component(s, step)
            for s, step in zip(spec.postprocessors, postprocessors, strict=True)
        ]
        self._features: tuple[str, ...] | None = None

    def fit(self, batch: Batch, *, context: FitContext) -> None:
        if self._features is not None:
            raise RuntimeError("Expected a fresh pipeline for each fit")
        if batch.sample_weight is not None and not self.estimator.capabilities.sample_weight:
            raise ValueError("Estimator does not support sample weights")
        self.estimator.fit(batch, context=context)
        self._features = context.schema.names

    def predict_all(self, X: DataFrame, *, context: DataFrame | None = None) -> Predictions:
        """Context contains only prediction-time data, keyed in the same order as X."""
        if self._features is None:
            raise RuntimeError("Pipeline is not fitted")
        if tuple(X.columns) != self._features:
            raise ValueError(f"Expected features in order: {self._features}")
        batch = Batch(X, inference_context=context)
        result = self.estimator.predict(batch)
        result.check_keys(batch)
        if not self.estimator.capabilities.prediction_fields.issubset(result.fields):
            raise ValueError("Estimator omitted declared prediction fields")
        for step in self.postprocessors:
            previous = result.fields.copy()
            result = step.transform(result, batch.inference_context)
            result.check_keys(batch)
            if not step.produces.issubset(result.fields):
                raise ValueError("Postprocessor omitted declared prediction fields")
            if not previous.columns.isin(result.fields.columns).all() or not previous.equals(
                result.fields[previous.columns]
            ):
                raise ValueError("Postprocessor must preserve previous prediction fields")
        return result

    def predict_proba(self, X: DataFrame, *, context: DataFrame | None = None) -> Series:
        return self.predict_all(X, context=context).probability

    def save(self, writer: ModelWriter) -> None:
        if self._features is None:
            raise RuntimeError("Pipeline is not fitted")
        state = {
            "version": 1,
            "features": self._features,
            "estimator": self._estimator_spec,
            "postprocessors": self._step_specs,
        }
        self.estimator.save(writer)
        writer.write_bytes("pipeline.json", json.dumps(state, allow_nan=False).encode())


def _component(spec: ComponentSpec, instance: Estimator | Postprocessor) -> dict:
    return {
        "name": spec.name, "parameters": deepcopy(dict(spec.parameters)),
        "implementation": _implementation(type(instance)),
    }


def _estimator_class(
    name: str, estimators: Mapping[str, type[Estimator]] | None,
) -> type[Estimator]:
    if estimators is None:
        estimators = {"logistic_regression": LogisticRegression}
    return estimators[name]


def build_pipeline(
    spec: PipelineSpec, *,
    estimators: Mapping[str, type[Estimator]] | None = None,
    postprocessors: Mapping[str, type[Postprocessor]] | None = None,
) -> BinaryPipeline:
    """Construct fresh instances from resolved classes, without importing a project."""
    catalog = postprocessors or {}
    cls = _estimator_class(spec.estimator.name, estimators)
    estimator = cls(**spec.estimator.parameters)
    steps = tuple(catalog[s.name](**s.parameters) for s in spec.postprocessors)
    return BinaryPipeline(estimator, steps, spec)


def load_pipeline(
    reader: ModelReader, *,
    estimators: Mapping[str, type[Estimator]] | None = None,
    postprocessors: Mapping[str, type[Postprocessor]] | None = None,
) -> BinaryPipeline:
    """Restore verified state using only the supplied prediction catalog."""
    state = json.loads(reader.read_bytes("pipeline.json"))
    if state["version"] != 1:
        raise ValueError("Unsupported pipeline version")

    # Early v1 archives recorded the built-in adapter before it moved under pipeline/.
    saved = state["estimator"]
    if (
        saved["name"] == "logistic_regression"
        and saved["implementation"] == "machine_learning_lib.sklearn.LogisticRegression"
    ):
        saved["implementation"] = _implementation(LogisticRegression)

    def spec(entry: dict) -> ComponentSpec:
        return ComponentSpec(entry["name"], entry["parameters"])

    recipe = PipelineSpec(
        spec(state["estimator"]), tuple(spec(step) for step in state["postprocessors"]),
    )
    catalog = postprocessors or {}
    estimator = _estimator_class(recipe.estimator.name, estimators)
    steps = [catalog[step.name] for step in recipe.postprocessors]
    for entry, cls in zip(
        [state["estimator"], *state["postprocessors"]],
        [estimator, *steps], strict=True,
    ):
        if entry["implementation"] != _implementation(cls):
            raise ValueError(f"Unexpected implementation for {entry['name']}")
    pipeline = BinaryPipeline(
        estimator.load(reader),
        tuple(cls(**s.parameters) for cls, s in zip(steps, recipe.postprocessors, strict=True)),
        recipe,
    )
    pipeline._features = tuple(state["features"])
    return pipeline

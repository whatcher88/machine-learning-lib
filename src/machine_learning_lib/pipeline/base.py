"""Shared fit and prediction lifecycle for every problem and estimator family."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, replace
from os import PathLike
from typing import Self, overload

import numpy as np
from pandas import DataFrame, Series

from ..contracts import Calibrator, Estimator, LearnedPostprocessor, Postprocessor
from ..types import (
    Batch,
    FeatureSchema,
    FitContext,
    ModelWriter,
    PipelineSpec,
    Predictions,
    PredictionSchema,
)
from .columns import ColumnGroup, ColumnTransformer
from .problems import Problem, problem_type

PIPELINE_VERSION = 2


class Pipeline:
    """Compose feature transforms, one estimator and optional output stages."""

    def __init__(
        self,
        *,
        problem: Problem | str,
        estimator: Estimator,
        preprocessors: Sequence[ColumnGroup] = (),
        calibrator: Calibrator | None = None,
        postprocessors: Sequence[Postprocessor] = (),
        inference_context: Sequence[str] = (),
    ):
        """Use a problem object or its YAML name with default settings."""
        if isinstance(problem, str):
            problem = problem_type(problem)()
        if not isinstance(problem, Problem):
            raise TypeError("Expected a problem instance or name")
        from .composition import describe

        preprocessors = tuple(preprocessors)
        postprocessors = tuple(postprocessors)
        if not all(isinstance(group, ColumnGroup) for group in preprocessors):
            raise TypeError("Expected ColumnGroup instances")
        spec = describe(
            problem,
            estimator,
            preprocessors,
            calibrator,
            postprocessors,
            inference_context=inference_context,
        )
        problem.check_estimator(
            estimator.capabilities,
            calibration=type(calibrator) if calibrator is not None else False,
        )
        # Snapshot each occurrence separately, including a step reused in two groups.
        self._bind(
            problem,
            spec,
            direct=True,
            preprocessors=tuple(
                ColumnGroup(group.columns, [deepcopy(step) for step in group.steps])
                for group in preprocessors
            ),
            estimator=deepcopy(estimator),
            calibrator=deepcopy(calibrator),
            postprocessors=tuple(deepcopy(step) for step in postprocessors),
        )

    @classmethod
    def _from_spec(cls, problem: Problem, spec: PipelineSpec, **stages) -> Self:
        """Bind already resolved stages without copying restored state or re-describing it."""
        model = cls.__new__(cls)
        model._bind(problem, spec, direct=False, **stages)
        return model

    def _bind(
        self,
        problem: Problem,
        spec: PipelineSpec,
        *,
        direct: bool,
        estimator: Estimator,
        preprocessors: Sequence[ColumnGroup] = (),
        calibrator: Calibrator | None = None,
        postprocessors: Sequence[Postprocessor] = (),
    ) -> None:
        self._direct = direct
        self.problem_definition = problem
        self.spec = spec
        self.preprocessors = tuple(preprocessors)
        self._columns = ColumnTransformer(
            preprocessors,
            categorical=estimator.capabilities.categorical,
            separate_unknown=estimator.capabilities.separate_unknown,
        )
        self.estimator = estimator
        self.calibrator = calibrator
        self.postprocessors = tuple(postprocessors)
        self.output_schema: PredictionSchema | None = None
        fields = set(estimator.capabilities.fields_for(self.problem))
        if calibrator is not None:
            if not set(calibrator.context_fields) <= set(spec.inference_context):
                raise ValueError("Missing declared calibrator context fields")
            self._score_field = "score" if "score" in fields else "raw_probability"
            if "probability" in fields:
                if "raw_probability" in fields:
                    raise ValueError("Calibration would overwrite raw_probability")
                fields.add("raw_probability")
            fields.add("probability")
        for step in postprocessors:
            if (
                isinstance(step, LearnedPostprocessor)
                and step.observed_field in spec.inference_context
            ):
                raise ValueError("Observed outcomes cannot be inference context fields")
            if not set(step.context_fields) <= set(spec.inference_context):
                raise ValueError("Missing declared postprocessor context fields")
            if missing := step.requires - fields:
                raise ValueError(f"Missing postprocessor inputs: {sorted(missing)}")
            if duplicates := step.produces & fields:
                raise ValueError(f"Postprocessor would overwrite fields: {sorted(duplicates)}")
            fields.update(step.produces)
        self.fields = tuple(sorted(fields))

    @property
    def problem(self) -> str:
        """Stable name used by fit contexts, component catalogs and archives."""
        return self.problem_definition.name

    def fresh(self) -> Self:
        """Copy an unfitted recipe without sharing mutable stages between fits."""
        if self.output_schema is not None:
            raise RuntimeError("Expected a fresh pipeline for each fit")
        return deepcopy(self, {id(self.spec): self.spec})

    @property
    def input_schema(self) -> FeatureSchema:
        if self._columns.schema is None:
            raise RuntimeError("Pipeline is not fitted")
        return self._columns.schema

    @property
    def schema(self) -> dict:
        if self.output_schema is None:
            raise RuntimeError("Pipeline is not fitted")
        return {
            "inputs": asdict(self.input_schema),
            "outputs": asdict(self.output_schema),
            "inference_context": self.spec.inference_context,
        }

    def transform(self, X: DataFrame) -> DataFrame:
        return self._columns.transform(X)

    def fit(
        self,
        batch: Batch,
        *,
        context: FitContext,
        select: Callable[[Batch], Batch] | None = None,
        calibration: Batch | None = None,
        correction: Batch | None = None,
    ) -> None:
        if self.output_schema is not None:
            raise RuntimeError("Expected a fresh pipeline for each fit")
        if self._direct:
            # A notebook may tune parameters between construction and fitting.
            from .composition import describe

            self.spec = describe(
                self.problem_definition,
                self.estimator,
                self.preprocessors,
                self.calibrator,
                self.postprocessors,
                inference_context=self.spec.inference_context,
            )
        if (
            context.positive_class is not None
            and self.spec.positive_class is not None
            and context.positive_class != self.spec.positive_class
        ):
            raise ValueError("Trainer positive class conflicts with the pipeline problem")
        if context.problem != self.problem:
            raise ValueError(f"Expected a {self.problem} fit context")
        learned = any(isinstance(step, LearnedPostprocessor) for step in self.postprocessors)
        if (self.calibrator is None) != (calibration is None):
            raise ValueError("Expected calibration rows exactly when a calibrator is configured")
        if learned != (correction is not None):
            raise ValueError("Expected correction rows exactly when a learned step is configured")
        seen = batch.keys
        for part in (context.stopping, calibration, correction):
            if part is not None:
                if not seen.intersection(part.keys).empty:
                    raise ValueError("Fit partitions must have disjoint keys")
                seen = seen.append(part.keys)
                _target(part)
        if batch.sample_weight is not None and not self.estimator.capabilities.sample_weight:
            raise ValueError("Estimator does not support sample weights")
        if context.stopping is not None and not self.estimator.capabilities.stopping:
            raise ValueError("Estimator does not support stopping rows")

        X = self._columns.fit_transform(batch.X, _target(batch))
        train = Batch(X, batch.y, batch.sample_weight)
        if select is not None:
            train = select(train)
        stopping = context.stopping
        if stopping is not None:
            stopping = Batch(self.transform(stopping.X), stopping.y, stopping.sample_weight)
        context = self.problem_definition.fit_context(
            _target(train),
            replace(
                context,
                schema=self.input_schema,
                stopping=stopping,
            ),
        )
        self.estimator.fit(train, context=context)
        output = PredictionSchema(
            self.problem,
            self.fields,
            tuple(context.class_mapping),
            context.positive_class,
            self.spec.units,
            self.spec.scale,
            self.calibrator is not None,
        )
        for step in self.postprocessors:
            step.bind_output(output)
        if calibration is not None:
            if not set(calibration.y) <= set(output.classes):
                raise ValueError("Unexpected calibration classes")
            raw = self._estimate(calibration.X, output)
            self.calibrator.fit(
                raw.fields[self._score_field],
                calibration.y.eq(output.positive_class).astype(int),
                **self._calibration_inputs(calibration.inference_context),
            )
        if correction is not None:
            self._predict(correction.X, correction.inference_context, output, correction=correction)
        self.output_schema = output

    def _calibration_inputs(self, context: DataFrame | None) -> dict[str, DataFrame]:
        # Preserve the original fit(scores, y) and transform(scores) call shapes.
        fields = self.calibrator.context_fields
        if not fields:
            return {}
        if context is None or not set(fields) <= set(context) or not context.columns.is_unique:
            raise ValueError(f"Expected calibrator context fields: {fields}")
        return {"context": context[list(fields)]}

    def _estimate(self, X: DataFrame, output: PredictionSchema) -> Predictions:
        batch = Batch(self.transform(X))
        predictions = self.estimator.predict(batch)
        predictions.check_keys(batch)
        declared = self.estimator.capabilities.fields_for(self.problem)
        fields = set(predictions.fields)
        if "probabilities" in fields:
            raise ValueError("Expected a separate ordered class probability matrix")
        if predictions.probabilities is not None:
            fields.add("probabilities")
        if fields != declared:
            raise ValueError("Estimator omitted declared prediction fields or added unknown fields")
        _validate_predictions(predictions, output)
        if self.calibrator is not None and "probability" in fields:
            return Predictions(
                predictions.fields.rename(columns={"probability": "raw_probability"}),
                predictions.probabilities,
            )
        return predictions

    def _predict(
        self,
        X: DataFrame,
        context: DataFrame | None,
        output: PredictionSchema,
        *,
        correction: Batch | None = None,
    ) -> Predictions:
        batch = Batch(X, inference_context=context)
        if (() if context is None else tuple(context)) != self.spec.inference_context:
            raise ValueError(f"Expected inference context fields: {self.spec.inference_context}")
        result = self._estimate(X, output)
        if self.calibrator is not None:
            probability = self.calibrator.transform(
                result.fields[self._score_field].copy(), **self._calibration_inputs(context)
            )
            if not isinstance(probability, Series) or not probability.index.equals(batch.keys):
                raise ValueError("Calibrator must preserve prediction keys")
            result = Predictions(
                result.fields.assign(probability=probability), result.probabilities
            )
            _validate_predictions(result, output)

        for step in self.postprocessors:
            previous = result.fields.copy()
            matrix = None if result.probabilities is None else result.probabilities.copy()
            inputs = context[list(step.context_fields)] if step.context_fields else None
            if correction is not None and isinstance(step, LearnedPostprocessor):
                observed = correction.y
                if step.observed_field is not None:
                    if correction.context is None or step.observed_field not in correction.context:
                        raise ValueError(f"Missing observed outcome {step.observed_field!r}")
                    observed = correction.context[step.observed_field]
                step.fit(result, observed, inputs)
            result = step.transform(result, inputs)
            result.check_keys(batch)
            if set(result.fields) != set(previous) | step.produces:
                raise ValueError(
                    "Postprocessor omitted declared prediction fields or added unknown fields"
                )
            if (
                not previous.equals(result.fields[previous.columns])
                or (matrix is not None and not matrix.equals(result.probabilities))
                or (matrix is None and result.probabilities is not None)
            ):
                raise ValueError("Postprocessor must preserve previous prediction fields")
            _validate_predictions(result, output)
        return result

    def predict(self, X: DataFrame, *, context: DataFrame | None = None) -> Predictions:
        if self.output_schema is None:
            raise RuntimeError("Pipeline is not fitted")
        return self._predict(X, context, self.output_schema)

    @property
    def predict_proba(self) -> Callable[..., Series | DataFrame]:
        """Expose the probability shortcut only for classification problems."""
        if self.problem_definition.target_kind != "class":
            raise AttributeError("This model does not produce class probabilities")
        return self._predict_proba

    def _predict_proba(
        self, X: DataFrame, *, context: DataFrame | None = None
    ) -> Series | DataFrame:
        predictions = self.predict(X, context=context)
        return getattr(predictions, self.problem_definition.required_output)

    # Compatibility with the original fitted-pipeline protocol.
    predict_all = predict

    @overload
    def save(self, writer: ModelWriter) -> None: ...

    @overload
    def save(self, writer: str | PathLike[str]) -> str: ...

    def save(self, writer: ModelWriter | str | PathLike[str]) -> str | None:
        """Write codec state to a writer, or a standalone archive to a path and return its SHA-256."""
        from .state import save_pipeline

        if isinstance(writer, (str, PathLike)):
            from .standalone import save_pipeline as save_archive

            return save_archive(self, writer)
        save_pipeline(self, writer)
        return None


# Existing type annotations and isinstance checks can keep using BasePipeline.
BasePipeline = Pipeline


def _target(batch: Batch) -> Series:
    if batch.y is None or batch.y.empty or batch.y.isna().any():
        raise ValueError("Expected a non-null target for every training row")
    return batch.y


def _validate_predictions(result: Predictions, output: PredictionSchema) -> None:
    for name in ("score", "value", "probability"):
        if name in result.fields:
            values = result.fields[name]
            if (
                values.dtype.kind not in "iuf"
                or values.isna().any()
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Expected finite numeric {name} values")
    if "probability" in result.fields and not result.probability.between(0, 1).all():
        raise ValueError("Expected probability in [0, 1]")
    if "label" in result.fields and not result.fields["label"].isin(output.classes).all():
        raise ValueError("Unexpected predicted class label")
    matrix = result.probabilities
    if matrix is not None:
        if tuple(matrix) != output.classes:
            raise ValueError("Unexpected probability class order")
        values = matrix.to_numpy(dtype=float)
        if not ((values >= 0) & (values <= 1)).all() or not np.allclose(values.sum(axis=1), 1):
            raise ValueError("Invalid class probabilities")

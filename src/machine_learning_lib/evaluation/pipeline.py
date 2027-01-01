"""Score a fitted predictor once, then slice the same predictions for each segment."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Protocol

from pandas import DataFrame

from ..types import Batch, Pipeline, Predictions, PredictionSchema, Report
from ._operating_point import SELECT
from .definitions import MetricObject
from .scoring import evaluate
from .segments import Segments


class _Predictor(Pipeline, Protocol):
    @property
    def output_schema(self) -> PredictionSchema | None: ...


@dataclass(frozen=True)
class EvaluationReport:
    predictions: Predictions
    report: Report

    @property
    def metrics(self) -> Mapping[str, float]:
        return self.report.scalars

    @property
    def segments(self) -> DataFrame | None:
        return self.report.tables.get("segments")

    @property
    def tables(self) -> Mapping[str, DataFrame]:
        return self.report.tables

    @property
    def counts(self) -> Mapping[str, int]:
        return self.report.counts

    @property
    def undefined(self) -> Mapping[str, str]:
        return self.report.undefined


def check_labels(schema: PredictionSchema, batch: Batch) -> None:
    """A model can only be scored on the classes that it was fitted with."""
    if schema.classes and batch.y is not None and not batch.y.isin(schema.classes).all():
        raise ValueError("Scored labels must be present in the fitted model's classes")


def score_predictions(
    schema: PredictionSchema, batch: Batch, predictions: Predictions, metrics, **options
) -> Report:
    """Use fitted class semantics and target units in task and interactive reports."""
    check_labels(schema, batch)
    report = evaluate(batch, predictions, metrics, positive_class=schema.positive_class, **options)
    segments = report.tables.get("segments")
    if segments is not None and "unit" in segments and schema.units:
        segments["unit"] = segments["unit"].replace(
            {"target": schema.units, "target_squared": f"{schema.units}²"}
        )
    return report


class PipelineEvaluator:
    """An independent scoring policy. Evaluator remains the project extension contract."""

    def __init__(self, metrics: Sequence[MetricObject], *, segments: Segments = None):
        if not metrics:
            raise ValueError("Expected at least one metric")
        self.metrics = tuple(metrics)
        self.segments = deepcopy(segments)

    def evaluate(self, pipeline: _Predictor, batch: Batch, *, threshold=SELECT) -> EvaluationReport:
        schema = pipeline.output_schema
        if schema is None:
            raise RuntimeError("Pipeline is not fitted")
        predictions = pipeline.predict(batch.X, context=batch.inference_context)
        report = score_predictions(
            schema,
            batch,
            predictions,
            self.metrics,
            segments=self.segments,
            threshold=threshold,
        )
        return EvaluationReport(predictions, report)

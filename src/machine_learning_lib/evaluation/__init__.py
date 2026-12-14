"""Combine registered scalar metrics and business evaluators on one scored population."""

import inspect
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from ..registry import Registry
from ..types import Batch, ComponentSpec, Predictions, Report
from ._operating_point import POLICY, SELECT
from .metrics import UndefinedMetric, operating_point, recall_at_1pct_fpr
from .segments import Segments, segment_digest, segment_schema, segment_table, validate_segments


def metric_definitions(metrics: tuple[ComponentSpec, ...], registry: Registry) -> dict:
    """Describe scoring policy independently of optional diagnostic segment definitions."""
    definitions = {}
    for item in metrics:
        entry = registry.lookup("evaluation", item.name)
        if entry.kind == "metric":
            inputs = [entry.options["input"]]
            outputs = {entry.name: entry.options["direction"]}
        else:
            inputs, outputs = sorted(entry.symbol.requires), entry.symbol.produces
        for name, direction in outputs.items():
            if name in definitions:
                raise ValueError(f"Duplicate evaluation output from {item.name}")
            definitions[name] = {
                "component": entry.name,
                "inputs": inputs,
                "direction": direction,
                "unit": entry.options.get("unit"),
                "version": 1,
            }
            if entry.symbol is recall_at_1pct_fpr:
                definitions[name].update(POLICY)
    return definitions


def _scalar(entry, component, batch, predictions, positive_class, threshold) -> Report:
    name = entry.options["input"]
    values = predictions.probabilities if name == "probabilities" else predictions.fields.get(name)
    if values is None:
        raise ValueError(f"Missing prediction field {name}")
    kwargs = {}
    parameters = inspect.signature(component).parameters
    if positive_class is not None and "positive_class" in parameters:
        kwargs["positive_class"] = positive_class
    if batch.sample_weight is not None:
        if "sample_weight" not in parameters:
            raise ValueError(f"{entry.name} does not support scoring weights")
        kwargs["sample_weight"] = batch.sample_weight
    if component is recall_at_1pct_fpr:
        point = operating_point(batch.y, values, threshold=threshold, **kwargs)
        scores = {} if point["reason"] else {entry.name: point["recall"]}
        undefined = {entry.name: point["reason"]} if point["reason"] else {}
        return Report(scores, {"operating_points": pd.DataFrame([point])}, undefined=undefined)
    try:
        return Report({entry.name: component(batch.y, values, **kwargs)})
    except UndefinedMetric as exc:
        return Report({}, undefined={entry.name: str(exc)})


def _score(batch, predictions, metrics, registry, positive_class, threshold=SELECT) -> Report:
    scores, tables, undefined = {}, {}, {}
    counts = {"rows": len(batch.keys)}
    sparse = None
    if not len(batch.keys):
        sparse = "empty segment"
    elif batch.sample_weight is not None and not (batch.sample_weight > 0).any():
        sparse = "zero total weight"
    for item in metrics:
        entry = registry.lookup("evaluation", item.name)
        if sparse and entry.symbol is not recall_at_1pct_fpr:
            outputs = [entry.name] if entry.kind == "metric" else entry.symbol.produces
            undefined.update(dict.fromkeys(outputs, sparse))
            continue
        component = entry.create(**item.parameters)
        if entry.kind == "metric":
            report = _scalar(entry, component, batch, predictions, positive_class, threshold)
            expected = {entry.name}
        else:
            if batch.sample_weight is not None and not component.supports_sample_weight:
                raise ValueError(f"{item.name} does not support scoring weights")
            fields = set(predictions.fields)
            if predictions.probabilities is not None:
                fields.add("probabilities")
            if batch.context is not None:
                fields.update(f"context.{key}" for key in batch.context)
            if missing := component.requires - fields:
                raise ValueError(f"{item.name} requires {sorted(missing)}")
            report = component.evaluate(batch, predictions)
            expected = set(component.produces)
        actual = report.scalars.keys() | report.undefined.keys()
        if actual != expected or report.scalars.keys() & report.undefined.keys():
            raise ValueError(f"{item.name} must return declared metrics {sorted(expected)}")
        if actual & (scores.keys() | undefined.keys()) or tables.keys() & report.tables.keys():
            raise ValueError(f"Duplicate evaluation output from {item.name}")
        for key, value in report.scalars.items():
            if not isfinite(value):
                raise ValueError(f"Nonfinite metric {key}")
            scores[key] = float(value)
        for key, count in report.counts.items():
            if key in counts and counts[key] != count:
                raise ValueError(f"Inconsistent evaluation count {key}")
            counts[key] = int(count)
        tables.update(report.tables)
        undefined.update(report.undefined)
    return Report(scores, tables, counts, undefined)


def evaluate(
    batch: Batch,
    predictions: Predictions,
    metrics: tuple[ComponentSpec, ...],
    *,
    registry: Registry | None = None,
    positive_class: int | str | None = None,
    segments: Segments = None,
    threshold=SELECT,
) -> Report:
    """Score once. Omit threshold to select it, or replay a saved value (None if unavailable)."""
    predictions.check_keys(batch)
    if threshold is not SELECT and threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, Real) or not isfinite(threshold):
            raise ValueError("Expected a finite numeric threshold or None")
        threshold = float(threshold)
    if batch.y is None or batch.y.empty or batch.y.isna().any():
        raise ValueError("Evaluation requires a target on every scored row")
    weights = batch.sample_weight
    if weights is not None and (
        weights.dtype.kind not in "iuf"
        or weights.isna().any()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not (weights > 0).any()
    ):
        raise ValueError("Expected finite nonnegative scoring weights with positive total")
    registry = registry or Registry()
    overall = _score(batch, predictions, metrics, registry, positive_class, threshold)
    if segments is None:
        return overall
    if "segments" in overall.tables:
        raise ValueError("Duplicate evaluation output segments")
    definitions = metric_definitions(metrics, registry)
    if any("policy" in definition for definition in definitions.values()):
        threshold = overall.tables["operating_points"].at[0, "threshold"]

    def score(subset, selected):
        return _score(subset, selected, metrics, registry, positive_class, threshold)

    table = segment_table(batch, predictions, segments, definitions, overall, score)
    tables = {**overall.tables, "segments": table}
    return Report(overall.scalars, tables, overall.counts, overall.undefined)


__all__ = [
    "evaluate", "metric_definitions", "segment_digest", "segment_schema", "validate_segments"
]

"""Combine registered scalar metrics and business evaluators on one scored population."""

import inspect
from math import isfinite

import numpy as np

from ..registry import Registry
from ..types import Batch, ComponentSpec, Predictions, Report


def evaluate(
    batch: Batch,
    predictions: Predictions,
    metrics: tuple[ComponentSpec, ...],
    *,
    registry: Registry | None = None,
    positive_class: int | str | None = None,
) -> Report:
    predictions.check_keys(batch)
    if batch.y is None or batch.y.empty or batch.y.isna().any():
        raise ValueError("Evaluation requires a target on every scored row")
    weights = batch.sample_weight
    if weights is not None and (
        weights.dtype.kind not in "iuf"
        or weights.isna().any()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not weights.sum()
    ):
        raise ValueError("Expected finite nonnegative scoring weights with positive total")
    registry = registry or Registry()
    scores, tables, undefined = {}, {}, {}
    counts = {"rows": len(batch.keys)}
    for item in metrics:
        entry = registry.lookup("evaluation", item.name)
        component = entry.create(**item.parameters)
        if entry.kind == "metric":
            name = entry.options["input"]
            if name == "probabilities":
                values = predictions.probabilities
            else:
                values = predictions.fields.get(name)
            if values is None:
                raise ValueError(f"Missing prediction field {name}")
            kwargs = {}
            parameters = inspect.signature(component).parameters
            if positive_class is not None and "positive_class" in parameters:
                kwargs["positive_class"] = positive_class
            if weights is not None:
                if "sample_weight" not in parameters:
                    raise ValueError(f"{item.name} does not support scoring weights")
                kwargs["sample_weight"] = weights
            report = Report({entry.name: component(batch.y, values, **kwargs)})
            expected = {entry.name}
        else:
            if weights is not None and not component.supports_sample_weight:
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


__all__ = ["evaluate"]

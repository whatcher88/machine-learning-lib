"""Bind diagnostic dimensions and slice already-scored batches without changing their order."""

import json
from collections.abc import Mapping
from hashlib import sha256

import numpy as np
import pandas as pd

from ..data.expressions import parse_condition
from ..types import Batch, Predictions, Report

Segments = list[str] | tuple[str, ...] | Mapping[str, Mapping[str, str]] | None


def segment_digest(segments: Segments) -> str:
    """Digest the report format and definitions separately from the scoring policy."""
    body = json.dumps({"version": 1, "segments": segments}, sort_keys=True, separators=(",", ":"))
    return sha256(body.encode()).hexdigest()


def _frame(batch: Batch) -> pd.DataFrame:
    # Inference-only context and undeclared outcomes are deliberately outside this namespace.
    columns = {}
    for i, name in enumerate(batch.keys.names):
        if name is not None:
            columns[name] = pd.Series(batch.keys.get_level_values(i), index=batch.keys)
    for part in (batch.X, batch.context):
        if part is None:
            continue
        for name, values in part.items():
            if name in columns and not columns[name].equals(values):
                raise ValueError(f"Ambiguous evaluation.segments column {name!r}")
            columns[name] = values
    return pd.DataFrame(columns, index=batch.keys)


def _schema(frame: pd.DataFrame) -> dict[str, str]:
    types = {
        "boolean": "BOOLEAN", "date": "DATE", "integer": "BIGINT", "floating": "DOUBLE",
        "mixed-integer-float": "DOUBLE", "string": "VARCHAR", "empty": "VARCHAR",
    }
    result = {}
    for name, series in frame.items():
        if isinstance(series.dtype, pd.CategoricalDtype):
            series = series.cat.categories
        kind = pd.api.types.infer_dtype(series, skipna=True)
        result[name] = types.get(kind, kind.upper())
    return result


def segment_schema(batch: Batch) -> dict[str, str]:
    """Logical types for conditions on the scored features, named keys and context."""
    return _schema(_frame(batch))


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _bind(segments: Segments, schema: Mapping[str, str]) -> dict:
    if segments is None:
        return {}
    if isinstance(segments, (list, tuple)) and segments:
        if not all(_text(name) for name in segments) or len(set(segments)) != len(segments):
            raise ValueError("evaluation.segments requires distinct named columns")
        if missing := set(segments) - schema.keys():
            raise ValueError(f"Unknown evaluation.segments columns: {sorted(missing)}")
        return dict.fromkeys(segments)
    if not isinstance(segments, Mapping) or not segments:
        raise ValueError("Expected a nonempty evaluation.segments column list or dimension map")
    bound = {}
    for name, labels in segments.items():
        if not _text(name) or not isinstance(labels, Mapping) or not labels:
            raise ValueError("Expected named evaluation.segments dimensions with conditions")
        bound[name] = {}
        for label, expression in labels.items():
            if not _text(label) or not _text(expression):
                raise ValueError(f"Expected a named condition in evaluation.segments.{name}")
            try:
                bound[name][label] = parse_condition(expression, schema)
            except ValueError as exc:
                raise ValueError(f"evaluation.segments.{name}.{label}: {exc}") from exc
    return bound


def validate_segments(segments: Segments, schema: Mapping[str, str]) -> set[str]:
    """Validate structure and expression types before fitting. Return referenced columns."""
    columns = set()
    for name, rules in _bind(segments, schema).items():
        if rules is None:
            columns.add(name)
        else:
            for rule in rules.values():
                columns.update(rule.columns)
    return columns


def _groups(frame: pd.DataFrame, segments: Segments, schema: Mapping[str, str] | None = None):
    schema = _schema(frame) if schema is None else schema
    for dimension, rules in _bind(segments, schema).items():
        if rules is None:
            values = frame[dimension]
            # pandas' categorical group index can drop nulls even with dropna=False.
            key = values.astype(object) if isinstance(values.dtype, pd.CategoricalDtype) else values
            groups = values.groupby(key, dropna=False, sort=False).indices
            missing = values.isna()
            covered, overlapping = len(values), 0
        else:
            groups = {}
            hits = np.zeros(len(frame), dtype=int)
            columns = set()
            for label, condition in rules.items():
                columns.update(condition.columns)
                indices = np.flatnonzero(condition.evaluate(frame).fillna(False))
                groups[label] = indices
                hits[indices] += 1
            missing = frame[list(columns)].isna().any(axis=1)
            covered = int((hits > 0).sum())
            overlapping = int((hits > 1).sum())
        missing_rows = int(missing.sum())
        for label, positions in groups.items():
            yield positions, {
                "dimension": dimension,
                "label": None if pd.isna(label) else str(label),
                "is_missing": bool(pd.isna(label)),
                "is_reference": False,
                "covered_rows": covered,
                "overlap_rows": overlapping,
                "missing_rows": missing_rows,
            }


def _slice(batch, predictions, positions):
    def take(data):
        return None if data is None else data.iloc[positions]

    subset = Batch(
        take(batch.X),
        take(batch.y),
        take(batch.sample_weight),
        take(batch.context),
        take(batch.inference_context),
        take(batch.source_keys),
    )
    return subset, Predictions(take(predictions.fields), take(predictions.probabilities))


def segment_table(
    batch,
    predictions,
    segments,
    definitions,
    overall,
    score,
    *,
    reference=None,
    schema=None,
    totals=None,
) -> pd.DataFrame:
    """Emit a long report, with the same metric definitions on each diagnostic subset.

    reference is the batch and the predictions that overall scored, when they are not the whole
    batch. schema has the types to bind the conditions to, in place of the inferred ones.
    totals(batch, predictions) gives more columns for the rows of a subset.
    """
    population = len(batch.keys)
    digest = segment_digest(segments)
    rows = []

    def append(subset: Batch, selected: Predictions, report: Report, group: dict):
        n = len(subset.keys)
        weight = float(n if subset.sample_weight is None else subset.sample_weight.sum())
        more = {} if totals is None else totals(subset, selected)
        for metric, definition in definitions.items():
            reason = report.undefined.get(metric)
            row = {
                "definition_digest": digest,
                **group,
                "population_rows": population,
                "rows": n,
                "share": n / population,
                "weight": weight,
                "metric": metric,
                "version": definition["version"],
                "direction": definition["direction"],
                "unit": definition["unit"],
                "value": report.scalars.get(metric),
                "status": "undefined" if reason else "ok",
                "reason": reason,
                **more,
            }
            if "policy" in definition:
                row.update(report.tables["operating_points"].iloc[0].to_dict())
            rows.append(row)

    whole = (batch, predictions) if reference is None else reference
    append(*whole, overall, {
        "dimension": "all", "label": "all", "is_missing": False, "is_reference": True,
        "covered_rows": len(whole[0].keys), "overlap_rows": 0, "missing_rows": 0,
    })
    for positions, group in _groups(_frame(batch), segments, schema):
        subset, selected = _slice(batch, predictions, positions)
        append(subset, selected, score(subset, selected), group)
    return pd.DataFrame.from_records(rows)

"""Learn a multiplicative correction from matched, fully observed held-out forecasts."""

from collections import Counter
from math import fsum, isfinite
from typing import Annotated, Literal, Self

import numpy as np
from pandas import DataFrame, Series
from pydantic import Field

from machine_learning_lib import LearnedPostprocessor, register
from machine_learning_lib.types import Predictions

from .._routing import group_rows, routes


def _units(values: Series) -> np.ndarray:
    if (
        values.dtype.kind not in "iuf"
        or values.isna().any()
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("Expected finite nonnegative units for every row")
    return values.to_numpy(dtype=float)


def _totals(raw, observed, min_rows=None):
    try:
        forecast = fsum(raw)
        actual = fsum(observed)
    except OverflowError as exc:
        raise ValueError("Expected finite unit totals") from exc
    totals = {"rows": len(raw), "forecast": forecast, "observed": actual}
    if min_rows is not None:
        if len(raw) < min_rows:
            return {**totals, "fallback": "sparse"}
        if not forecast:
            return {**totals, "fallback": "zero_total"}
    factor = actual / forecast if forecast else 1.0
    if not isfinite(factor):
        raise ValueError("Expected a finite unit correction factor")
    return {**totals, "factor": factor}


@register.postprocessor("unit_bias")
class UnitBias(LearnedPostprocessor):
    """Scale a named nonnegative forecast, retaining the original and its row keys."""

    requires = frozenset({"raw_units"})
    produces = frozenset({"units"})

    def __init__(
        self,
        group_by: str | None = None,
        min_rows: Annotated[int, Field(gt=0)] = 1,
        fallback: Literal["global"] = "global",
        observed_field: str | None = None,
        input_field: str = "raw_units",
        output_field: str = "units",
    ):
        if type(min_rows) is not int or min_rows < 1 or fallback != "global":
            raise ValueError("Expected positive group support and global fallback")
        fields = [input_field, output_field]
        fields.extend(v for v in (group_by, observed_field) if v is not None)
        if not all(isinstance(name, str) and name.strip() for name in fields):
            raise ValueError("Expected nonempty field names")
        if input_field == output_field:
            raise ValueError("Unit correction must preserve its raw input")
        if observed_field is not None and group_by == observed_field:
            raise ValueError("Cannot group by the observed outcome")
        self.policy = {
            "group_by": group_by,
            "min_rows": min_rows,
            "fallback": fallback,
            "observed_field": observed_field,
            "input_field": input_field,
            "output_field": output_field,
        }
        self.min_rows = min_rows
        self.context_fields = (group_by,) if group_by else ()
        self.observed_field = observed_field
        self.input_field = input_field
        self.output_field = output_field
        self.requires = frozenset({input_field})
        self.produces = frozenset({output_field})
        self.fallback_counts: dict[str, int] = {}

    def fit(
        self, predictions: Predictions, observed: Series, context: DataFrame | None
    ) -> Self:
        if self.state is not None:
            raise RuntimeError("Expected a fresh unit correction")
        if observed is None or observed.empty or not predictions.keys.equals(observed.index):
            raise ValueError("Expected nonempty observed units aligned with prediction keys")
        raw = _units(predictions.fields[self.input_field])
        actual = _units(observed)
        groups = group_rows(predictions.keys, self.context_fields, context)
        self.state = {
            "policy": self.policy.copy(),
            "global": _totals(raw, actual),
            "missing_rows": len(groups.pop(None, ())),
            "groups": [
                {"value": name, **_totals(raw[rows], actual[rows], self.min_rows)}
                for name, rows in groups.items()
            ],
        }
        return self

    def restore(self, reader) -> None:
        super().restore(reader)
        if self.state.get("policy") != self.policy:
            raise ValueError("Unit correction policy disagrees with fitted state")

    def transform(self, predictions: Predictions, context: DataFrame | None) -> Predictions:
        if self.state is None:
            raise RuntimeError("Unit correction is not fitted")
        if self.output_field in predictions.fields:
            raise ValueError(f"Unit correction would overwrite {self.output_field!r}")
        raw = _units(predictions.fields[self.input_field])
        corrected = np.empty_like(raw)
        counts = Counter()
        assignments = routes(predictions.keys, self.context_fields, context, self.state, counts)
        with np.errstate(over="ignore"):
            for rows, mapping in assignments:
                corrected[rows] = raw[rows] * mapping["factor"]
        if not np.isfinite(corrected).all():
            raise ValueError("Nonfinite corrected units")
        self.fallback_counts = dict(counts)
        return Predictions(
            predictions.fields.assign(**{self.output_field: corrected}), predictions.probabilities
        )

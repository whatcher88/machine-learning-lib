"""Learn a multiplicative correction from matched, fully observed held-out forecasts."""

from collections import Counter
from math import fsum, isfinite
from typing import Annotated, Literal, Self

import numpy as np
from pandas import DataFrame, Series, Timedelta, to_datetime
from pandas.api.types import is_bool_dtype, is_numeric_dtype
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


def _totals(raw, observed, min_rows=None, *, towards=None, prior=0.0, limits=(None, None)):
    try:
        forecast = fsum(raw)
        actual = fsum(observed)
    except OverflowError as exc:
        raise ValueError("Expected finite unit totals") from exc
    totals = {"rows": len(raw), "forecast": forecast, "observed": actual}
    if min_rows is not None:
        if len(raw) < min_rows:
            return {**totals, "fallback": "sparse"}
        if not forecast and not prior:
            return {**totals, "fallback": "zero_total"}
    if towards is not None and prior:
        # Add units with the company factor, so a group with few sales stays close to it.
        factor = (actual + prior * towards) / (forecast + prior)
    else:
        factor = actual / forecast if forecast else 1.0
    if not isfinite(factor):
        raise ValueError("Expected a finite unit correction factor")
    low, high = limits
    factor = factor if low is None else max(factor, low)
    factor = factor if high is None else min(factor, high)
    return {**totals, "factor": factor}


@register.postprocessor("unit_bias")
class UnitBias(LearnedPostprocessor):
    """Scale a named nonnegative forecast, retaining the original and its row keys."""

    requires = frozenset({"raw_units"})
    produces = frozenset({"units"})
    later_parameters = ("prior_units", "min_factor", "max_factor")

    def __init__(
        self,
        group_by: str | None = None,
        min_rows: Annotated[int, Field(gt=0)] = 1,
        fallback: Literal["global"] = "global",
        observed_field: str | None = None,
        input_field: str = "raw_units",
        output_field: str = "units",
        prior_units: float = 0.0,
        min_factor: float | None = None,
        max_factor: float | None = None,
    ):
        """prior_units keeps small groups close to the global factor. The limits apply to all."""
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
        low, high = min_factor, max_factor
        if (
            not (isfinite(prior_units) and prior_units >= 0)
            or any(v is not None and not (isfinite(v) and v >= 0) for v in (low, high))
            or (low is not None and high is not None and low > high)
        ):
            raise ValueError("Expected prior units and factor limits of zero or more, in order")
        # Saved only when used, so a correction from before these options still loads.
        limits = {"prior_units": prior_units or None, "min_factor": low, "max_factor": high}
        self.policy.update({name: v for name, v in limits.items() if v is not None})
        self.prior_units, self.limits = prior_units, (low, high)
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
        overall = _totals(raw, actual, limits=self.limits)
        shared = {
            "towards": overall["factor"], "prior": self.prior_units, "limits": self.limits
        }
        self.state = {
            "policy": self.policy.copy(),
            "global": overall,
            "missing_rows": len(groups.pop(None, ())),
            "groups": [
                {"value": name, **_totals(raw[rows], actual[rows], self.min_rows, **shared)}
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


def rolling_unit_bias(
    rows: DataFrame,
    *,
    date: str,
    forecast: str,
    sold: str,
    group_by: str | None = None,
    learn_from: str | None = None,
    days: int = 14,
    dates: int = 8,
    prior_units: float = 0.0,
    min_factor: float | None = None,
    max_factor: float | None = None,
) -> Series:
    """Return the factor for each row that was known on its date.

    A forecast covers the days days after its date, so a date learns only from forecasts at
    least that old, and from the last dates of them. Without any, the factor is 1. learn_from
    names a true or false column to learn from part of the rows.
    """
    if days < 1 or dates < 1:
        raise ValueError("Expected at least one day and one date")
    if not rows.index.is_unique:
        raise ValueError("Expected one row per key")
    if is_numeric_dtype(rows[date]) or rows[date].isna().any():
        raise ValueError(f"Expected dates on every row of {date}")
    # A change of the clocks must not make 14 days one hour short.
    when = to_datetime(rows[date]).dt.tz_localize(None)
    usable = rows[forecast].notna()
    if learn_from is not None:
        flags = rows[learn_from].infer_objects()
        if flags.isna().any() or not is_bool_dtype(flags):
            raise ValueError(f"Expected true or false on every row of {learn_from}")
        usable &= flags.astype(bool)
    known = np.sort(when[usable].unique())
    context = None if group_by is None else rows[[group_by]]
    result = Series(1.0, index=rows.index, name="factor")
    for day in when.unique():
        finished = known[known <= day - Timedelta(days=days)][-dates:]
        if not len(finished):
            continue
        past, now = usable & when.isin(finished), when == day
        correction = UnitBias(
            group_by=group_by, prior_units=prior_units, min_factor=min_factor, max_factor=max_factor
        )
        correction.fit(
            Predictions(rows.loc[past, [forecast]].set_axis(["raw_units"], axis=1)),
            rows.loc[past, sold],
            None if context is None else context[past],
        )
        ones = Predictions(DataFrame({"raw_units": 1.0}, index=rows.index[now]))
        found = correction.transform(ones, None if context is None else context[now])
        result[now] = found.fields["units"]
    return result

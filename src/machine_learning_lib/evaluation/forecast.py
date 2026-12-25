"""Every number needed to compare finished forecasts of units, in one pass over the rows."""

import numpy as np
import pandas as pd

from .. import register
from ..contracts import Evaluator
from ..types import Batch, Predictions, Report
from .metrics import _regression

_SHARED = {"rmse": "min", "total_vs_sales": None, "absolute_error_share": "min"}


def _flag(context: pd.DataFrame, name: str) -> np.ndarray:
    values = context[name]
    if values.isna().any() or not pd.api.types.is_bool_dtype(values.infer_objects()):
        raise ValueError(f"Expected true or false on every row of {name}")
    return values.to_numpy(dtype=bool)


def _count(context: pd.DataFrame, name: str) -> np.ndarray:
    values = pd.to_numeric(context[name]).to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f"Expected a number of units on every row of {name}")
    return values


@register.evaluator("unit_forecast")
class UnitForecast(Evaluator):
    """Score a forecast by row, by product across stores, and by the total of each date.

    main names a true or false column with the rows that count in the ranking. Each name in
    populations adds the same scores for its own rows, and all_rows is always added. Each name
    in other_units is another count of the same sales, for example without the largest orders.
    It adds the scores of the main rows against that count.
    """

    requires = frozenset({"value"})
    produces = {**_SHARED, "company_error_share": "min", "weekly_miss": "min"}
    later_parameters = ("other_units",)

    def __init__(
        self,
        date: str,
        product: str,
        main: str,
        populations: list[str] | None = None,
        other_units: list[str] | None = None,
    ):
        populations, other_units = list(populations or ()), list(other_units or ())
        names = [main, *populations, *other_units]
        if "all_rows" in names or len(set(names)) != len(names):
            raise ValueError(
                "main, populations and other_units must be different columns, without all_rows"
            )
        self.date, self.product, self.main = date, product, main
        self.populations, self.other_units = populations, other_units
        columns = {date, product, *names}
        self.requires = frozenset({"value", *(f"context.{name}" for name in columns)})
        self.produces = dict(type(self).produces) | {
            f"{score}_{name}": direction
            for name in (*populations, *other_units, "all_rows")
            for score, direction in _SHARED.items()
        }

    def evaluate(self, batch: Batch, predictions: Predictions) -> Report:
        predictions.check_keys(batch)
        units, forecast = _regression(batch.y, predictions.value)
        scores, undefined = {}, {}

        def add(name, value, reason=None):
            if reason:
                undefined[name] = reason
            else:
                scores[name] = float(value)

        def shared(rows, suffix="", units=units):
            y, p = units[rows], forecast[rows]
            empty = None if len(y) else "no rows"
            unsold = empty or (None if y.sum() > 0 else "no units sold")
            add("rmse" + suffix, 0 if empty else np.sqrt(np.mean((p - y) ** 2)), empty)
            add("total_vs_sales" + suffix, 0 if unsold else p.sum() / y.sum() - 1, unsold)
            error = 0 if unsold else abs(p - y).sum() / y.sum()
            add("absolute_error_share" + suffix, error, unsold)
            return unsold

        main = _flag(batch.context, self.main)
        unsold = shared(main)
        rows = pd.DataFrame({"units": units[main], "forecast": forecast[main]})
        keys = batch.context.loc[main, [self.date, self.product]]
        for name, empty in keys.isna().sum().items():
            if empty:
                raise ValueError(f"Found {empty} main rows without {name}")
        date, product = keys[self.date].to_numpy(), keys[self.product].to_numpy()
        company = rows.groupby([date, product], sort=False).sum()
        error = (company["forecast"] - company["units"]).abs().sum()
        add("company_error_share", 0 if unsold else error / units[main].sum(), unsold)
        totals = rows.groupby(date, sort=False).sum()
        quiet = unsold or ("a date without units sold" if (totals["units"] <= 0).any() else None)
        miss = 0 if quiet else (totals["forecast"] / totals["units"] - 1).abs().mean()
        add("weekly_miss", miss, quiet)
        for name in self.populations:
            shared(_flag(batch.context, name), f"_{name}")
        for name in self.other_units:
            shared(main, f"_{name}", _count(batch.context, name))
        shared(np.ones(len(units), dtype=bool), "_all_rows")
        return Report(scores, counts={"rows": len(units)}, undefined=undefined)

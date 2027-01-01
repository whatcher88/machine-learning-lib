"""A join formula is read as text and worked out on columns. Nothing in it runs as code."""

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib.data.formulas import parse_formula

ROWS = pd.DataFrame(
    {"chance": [0.25, 0.70, 0.60, 0.85], "size": [2, 2, 4, 5], "units": [1.9, 2.6, 5.2, 7.3]},
    index=pd.Index(["a", "b", "c", "d"], name="row_id"),
)
CUTOFFS = "where(chance < sells_from, 0, where(size < regression_from, size, max(units, 0)))"


@pytest.mark.parametrize(("source", "parameters", "expected"), [
    ("units", {}, [1.9, 2.6, 5.2, 7.3]),
    ("chance * max(units, 1)", {}, [0.475, 1.82, 3.12, 6.205]),
    (CUTOFFS, {"sells_from": 0.4, "regression_from": 4}, [0, 2, 5.2, 7.3]),
    (CUTOFFS, {"sells_from": 0.4, "regression_from": 5}, [0, 2, 4, 7.3]),
    ("min(units, 5)", {}, [1.9, 2.6, 5, 5]),
    ("max(units, size, 3)", {}, [3, 3, 5.2, 7.3]),
    ("-units + 1", {}, [-0.9, -1.6, -4.2, -6.3]),
    ("(chance + units) / 2 - 1", {}, [0.075, 0.65, 1.9, 3.075]),
    ("where(size == 4, 1, 0)", {}, [0, 0, 1, 0]),
    ("where(size != 4, 1, 0)", {}, [1, 1, 0, 1]),
    ("where(chance >= 0.7, 1, 0) + where(chance <= 0.25, 1, 0)", {}, [1, 1, 0, 1]),
    ("where(units > limit, limit, units)", {"limit": 3}, [1.9, 2.6, 3, 3]),
])
def test_formula_values(source, parameters, expected):
    result = parse_formula(source).evaluate({**ROWS, **parameters})
    assert result.dtype == np.float64
    pd.testing.assert_series_equal(
        result, pd.Series(expected, index=ROWS.index, dtype=float), check_names=False
    )


def test_formula_text_and_names():
    formula = parse_formula("  where( chance<sells_from ,0,units ) ")
    assert formula.source == "where(chance < sells_from, 0, units)"
    assert formula.names == ("chance", "sells_from", "units")


@pytest.mark.parametrize("source", [
    "", "units +", "__import__('os')", "units.clip(0)", "units[0]", "lambda: 1", "units ** 2",
    "units if chance else 0", "True", "'text'", "None", "units; 1", "pow(units, 2)",
    "chance and units", "not chance", "0.1 < chance < 0.9", "chance < 1", "max(units)", "min()",
    "max(units, 1, key=abs)", "max(*units)", "where(chance, 1, 0)", "where(chance < 1, 1)",
    "where(chance < 1, 1, 0, 2)", "max(chance < 1, 0)", "units + (chance < 1)", "units // 2",
    "units % 2", "+units", "[units]", "units, chance",
    "units * 1e999", "units + " + "9" * 400, "-" * 2000 + "units",
])
def test_invalid_formulas(source):
    with pytest.raises(ValueError, match="Invalid formula"):
        parse_formula(source)


def test_evaluate_needs_every_name_and_one_table():
    formula = parse_formula("chance * units")
    with pytest.raises(ValueError, match="units"):
        formula.evaluate({"chance": ROWS.chance})
    with pytest.raises(ValueError, match="column"):
        parse_formula("limit + 1").evaluate({"limit": 3})
    with pytest.raises(ValueError, match="same rows"):
        formula.evaluate({"chance": ROWS.chance, "units": ROWS.units.iloc[::-1]})


STOCK = pd.DataFrame({"units": [3.0, 0.0, 4.0], "stock": [0.0, 0.0, 2.0]})


@pytest.mark.parametrize(("source", "expected"), [
    ("units / stock", [np.nan, np.nan, 2]),
    ("where(units / stock < 2, 0, units)", [np.nan, np.nan, 4]),
    ("min(units / stock, 50)", [np.nan, np.nan, 2]),
    ("max(units / stock, 1)", [np.nan, np.nan, 2]),
    ("where(stock == 0, 0, units / stock)", [0, 0, 2]),
    ("units * (1 / 0)", [np.nan, np.nan, np.nan]),
])
def test_a_number_that_cannot_be_worked_out_is_never_hidden(source, expected):
    """A division by zero is missing in the result, unless where keeps it out of the row."""
    result = parse_formula(source).evaluate(STOCK)
    pd.testing.assert_series_equal(result, pd.Series(expected, dtype=float), check_names=False)

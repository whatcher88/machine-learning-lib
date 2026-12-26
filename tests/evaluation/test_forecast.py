"""Every number of a forecast leaderboard, from one table of finished forecasts."""

import pandas as pd
import pytest

from machine_learning_lib import Batch, Predictions
from machine_learning_lib.evaluation import evaluate, metric_definitions
from machine_learning_lib.registry import Registry
from machine_learning_lib.types import ComponentSpec

SPEC = ComponentSpec(
    "unit_forecast", {"date": "day", "product": "item", "main": "main", "populations": ["restocked"]}
)
ROWS = pd.DataFrame(
    [
        # day, item, main, restocked, units, forecast
        ("d1", "a", True, False, 4, 2),
        ("d1", "a", True, False, 0, 2),
        ("d1", "b", True, False, 6, 8),
        ("d2", "a", True, False, 10, 5),
        ("d2", "b", False, True, 2, 1),
        ("d2", "b", False, False, 0, 9),
    ],
    columns=["day", "item", "main", "restocked", "units", "forecast"],
)


def score(rows=ROWS, spec=SPEC):
    context = rows[["day", "item", "main", "restocked"]]
    batch = Batch(rows[["forecast"]], rows["units"].astype(float), context=context)
    value = Predictions(rows[["forecast"]].astype(float).set_axis(["value"], axis=1))
    return evaluate(batch, value, (spec,))


def test_hand_calculated_scores():
    scores = score().scalars
    # Main rows: units 20, forecast 17, errors 2, 2, 2 and 5.
    assert scores["rmse"] == pytest.approx((37 / 4) ** 0.5)
    assert scores["total_vs_sales"] == pytest.approx(17 / 20 - 1)
    assert scores["absolute_error_share"] == pytest.approx(11 / 20)
    # The two stores of item a cancel out on d1.
    assert scores["company_error_share"] == pytest.approx((0 + 2 + 5) / 20)
    # d1 is 12 against 10. d2 is 5 against 10.
    assert scores["weekly_miss"] == pytest.approx((0.2 + 0.5) / 2)
    assert scores["total_vs_sales_restocked"] == pytest.approx(-0.5)
    assert scores["rmse_restocked"] == 1
    assert scores["total_vs_sales_all_rows"] == pytest.approx(27 / 22 - 1)
    assert scores["absolute_error_share_all_rows"] == pytest.approx(21 / 22)


def test_shares_need_units_sold():
    rows = ROWS.assign(units=ROWS["units"].where(~ROWS["restocked"], 0))
    report = score(rows)
    assert report.scalars["rmse_restocked"] == 1
    assert report.undefined["total_vs_sales_restocked"] == "no units sold"
    empty = score(ROWS.assign(restocked=False))
    assert empty.undefined["rmse_restocked"] == "no rows"


def test_flags_must_be_true_or_false():
    with pytest.raises(ValueError, match="main"):
        score(ROWS.assign(main=[1, 1, 1, 1, 0, None]))


@pytest.mark.parametrize("column", ["day", "item"])
def test_a_main_row_needs_its_date_and_product(column):
    rows = ROWS.astype({column: object})
    with pytest.raises(ValueError, match=f"1 main rows without {column}"):
        score(rows.assign(**{column: rows[column].mask(rows.index == 1)}))
    # The other rows only add to scores that do not group by date or product.
    score(rows.assign(**{column: rows[column].mask(rows.index == 5)}))


def test_names_follow_the_populations_and_a_total_has_no_better_side():
    found = metric_definitions((SPEC,), Registry())
    assert found["rmse"]["inputs"] == [
        "context.day", "context.item", "context.main", "context.restocked", "value"
    ]
    assert found["rmse"]["direction"] == "min"
    assert found["total_vs_sales"]["direction"] is None
    assert "rmse_restocked" in found and "rmse_all_rows" in found
    with pytest.raises(ValueError, match="populations"):
        Registry().lookup("evaluation", "unit_forecast").create(
            date="day", product="item", main="main", populations=["all_rows"]
        )


def test_the_same_sales_can_be_counted_in_another_way():
    """Without the largest orders, for example. Only the main rows are scored against it."""
    rows = ROWS.assign(usual=[4, 0, 6, 5, 1, 0])
    spec = ComponentSpec("unit_forecast", {**SPEC.parameters, "other_units": ["usual"]})
    context = rows[["day", "item", "main", "restocked", "usual"]]
    batch = Batch(rows[["forecast"]], rows["units"].astype(float), context=context)
    value = Predictions(rows[["forecast"]].astype(float).set_axis(["value"], axis=1))
    scores = evaluate(batch, value, (spec,)).scalars
    # Usual units 15, forecast 17, errors 2, 2, 2 and 0.
    assert scores["rmse_usual"] == pytest.approx((12 / 4) ** 0.5)
    assert scores["total_vs_sales_usual"] == pytest.approx(17 / 15 - 1)
    assert scores["absolute_error_share_usual"] == pytest.approx(6 / 15)
    assert scores["rmse"] == score().scalars["rmse"]


def test_other_units_must_be_numbers_with_their_own_name():
    entry = Registry().lookup("evaluation", "unit_forecast")
    with pytest.raises(ValueError, match="different"):
        entry.create(**SPEC.parameters, other_units=["restocked"])
    rows = ROWS.assign(usual=[4, 0, 6, None, 1, 0])
    context = rows[["day", "item", "main", "restocked", "usual"]]
    batch = Batch(rows[["forecast"]], rows["units"].astype(float), context=context)
    value = Predictions(rows[["forecast"]].astype(float).set_axis(["value"], axis=1))
    spec = ComponentSpec("unit_forecast", {**SPEC.parameters, "other_units": ["usual"]})
    with pytest.raises(ValueError, match="usual"):
        evaluate(batch, value, (spec,))


def test_a_board_that_does_not_use_other_units_keeps_its_identity():
    entry = Registry().lookup("evaluation", "unit_forecast")
    assert "other_units" not in entry.settings(SPEC.parameters)

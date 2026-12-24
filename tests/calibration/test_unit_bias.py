"""Unit correction needs observed quantities only during its independent fit."""

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib import Predictions, rolling_unit_bias
from machine_learning_lib.pipeline.postprocessors import UnitBias


def forecast(values, name="raw_units"):
    return Predictions(pd.DataFrame({name: values}))


def test_supported_zero_total_sparse_missing_and_unseen(memory_files):
    model = UnitBias(group_by="group", min_rows=2)
    historical = forecast([0, 0, 2, 4, 8, 0])
    context = pd.DataFrame({"group": ["zero", "zero", "fit", "fit", "sparse", None]})
    model.fit(historical, pd.Series([3, 1, 4, 8, 5, 0]), context)
    assert model.state["global"] == {"rows": 6, "forecast": 14, "observed": 21, "factor": 1.5}
    assert model.state["missing_rows"] == 1
    assert [g["rows"] for g in model.state["groups"]] == [2, 2, 1]
    model.save(memory_files)
    restored = UnitBias(group_by="group", min_rows=2)
    restored.restore(memory_files)
    future = forecast([2, 4, 6, 2, 8, 0])
    context = pd.DataFrame({"group": ["sparse", "fit", "zero", "other", None, "fit"]})
    for stage in (model, restored):
        result = stage.transform(future, context)
        assert result.fields.units.tolist() == [3, 8, 9, 3, 12, 0]
        assert result.fields.raw_units.equals(future.fields.raw_units)
        assert stage.fallback_counts == {"sparse": 1, "zero_total": 1, "unseen": 1, "missing": 1}
        with pytest.raises(RuntimeError, match="fresh"):
            stage.fit(future, result.fields.units, context)


def test_global_zero_denominator_selects_identity():
    correction = UnitBias(input_field="value", output_field="corrected")
    correction.fit(forecast([0, 0], "value"), pd.Series([2, 4]), None)
    assert correction.state["global"]["factor"] == 1.0
    result = correction.transform(forecast([0, 3, 6], "value"), None)
    assert result.fields.corrected.tolist() == [0, 3, 6]
    with pytest.raises(ValueError, match="overwrite"):
        correction.transform(result, None)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1, "four"])
def test_missing_or_invalid_units_rejected(bad):
    model = UnitBias()
    with pytest.raises(ValueError, match="nonnegative"):
        model.fit(forecast([1, 2]), pd.Series([bad, 3]), None)
    with pytest.raises(ValueError, match="nonnegative"):
        model.fit(forecast([1, bad]), pd.Series([2, 3]), None)


def test_correction_enforces_key_alignment_and_input_availability():
    with pytest.raises(ValueError, match="aligned"):
        UnitBias().fit(forecast([1, 2]), pd.Series([2, 3], index=[1, 0]), None)
    with pytest.raises(ValueError, match="aligned"):
        UnitBias(group_by="region").fit(forecast([1, 2]), pd.Series([2, 3]), None)
    with pytest.raises(ValueError, match="observed outcome"):
        UnitBias(group_by="actual", observed_field="actual")
    with pytest.raises(ValueError, match="preserve"):
        UnitBias(input_field="units")
    with pytest.raises(ValueError, match="support"):
        UnitBias(min_rows=0)


def test_correction_policy_must_match_saved_state(memory_files):
    stage = UnitBias(group_by="group", min_rows=2)
    stage.fit(forecast([1, 2]), pd.Series([4, 5]), pd.DataFrame({"group": ["a", "a"]}))
    stage.save(memory_files)
    with pytest.raises(ValueError, match="correction policy"):
        UnitBias(group_by="other", min_rows=2).restore(memory_files)


LIMITS = {"prior_units": 10, "min_factor": 0.5, "max_factor": 2}


def test_small_groups_stay_close_to_the_company_factor():
    model = UnitBias(group_by="group", **LIMITS)
    context = pd.DataFrame({"group": ["big", "small", "new", "over"]})
    model.fit(forecast([100, 2, 0, 98]), pd.Series([150, 6, 40, 4]), context)
    assert model.state["global"]["factor"] == 1
    factors = {g["value"]: g["factor"] for g in model.state["groups"]}
    assert factors["big"] == pytest.approx(160 / 110)
    assert factors["small"] == pytest.approx(16 / 12)
    # It was forecast at zero while it sold: 50 / 10 would multiply by 5.
    assert factors["new"] == 2
    assert factors["over"] == 0.5


def test_limits_need_a_sensible_range(memory_files):
    for limits in ({"min_factor": 2, "max_factor": 1}, {"prior_units": -1}, {"min_factor": -0.5}):
        with pytest.raises(ValueError, match="factor"):
            UnitBias(**limits)
    stage = UnitBias(**LIMITS)
    stage.fit(forecast([1, 2]), pd.Series([4, 5]), None)
    assert stage.state["global"]["factor"] == 2
    stage.save(memory_files)
    with pytest.raises(ValueError, match="correction policy"):
        UnitBias().restore(memory_files)
    UnitBias(**LIMITS).restore(memory_files)


def test_a_correction_saved_before_the_limits_has_the_same_policy():
    assert set(UnitBias().policy) == {
        "group_by", "min_rows", "fallback", "observed_field", "input_field", "output_field"
    }


def weeks(count, **columns):
    days = pd.date_range("2026-01-05", periods=count, freq="7D")
    return pd.DataFrame({"day": days, **columns}, index=[f"row{i}" for i in range(count)])


def test_each_date_learns_only_from_finished_dates():
    rows = weeks(5, forecast=[10.0] * 5, sold=[20.0, 5.0, 10.0, 999.0, 999.0])
    names = {"date": "day", "forecast": "forecast", "sold": "sold"}
    factors = rolling_unit_bias(rows, **names, days=14, dates=2)
    assert factors.index.equals(rows.index)
    # Week 3 knows week 1, week 4 knows weeks 1 and 2, and week 5 only the last two finished.
    assert factors.tolist() == [1, 1, 2, 1.25, 0.75]


def test_rolling_factors_by_group_learn_from_chosen_rows():
    one = weeks(3, forecast=[10.0, None, 10.0], sold=[20.0, 1.0, 1.0], group="a", stocked=True)
    two = weeks(3, forecast=10.0, sold=[5.0, 1.0, 1.0], group="b", stocked=True)
    empty = weeks(3, forecast=10.0, sold=0.0, group="a", stocked=False)
    rows = pd.concat([one, two, empty], ignore_index=True).assign(late="c")
    names = {"date": "day", "forecast": "forecast", "sold": "sold", "learn_from": "stocked"}
    assert rolling_unit_bias(rows, **names)[[2, 5, 8]].tolist() == [1.25, 1.25, 1.25]
    by_group = rolling_unit_bias(rows, **names, group_by="group")
    assert by_group[[2, 5, 8]].tolist() == [2, 0.5, 2]
    rows.loc[5, "group"] = "unseen"
    assert rolling_unit_bias(rows, **names, group_by="group")[5] == 1.25


def test_rolling_factors_need_real_dates_and_complete_flags():
    names = {"date": "day", "forecast": "forecast", "sold": "sold"}
    rows = weeks(3, forecast=10.0, sold=20.0)
    with pytest.raises(ValueError, match="dates"):
        rolling_unit_bias(rows.assign(day=[20260831, 20260907, 20260914]), **names)
    with pytest.raises(ValueError, match="true or false"):
        rolling_unit_bias(rows.assign(ok=[True, None, True]), **names, learn_from="ok")
    # The clocks change between these two dates in Chile.
    days = pd.to_datetime(["2026-08-31", "2026-09-07", "2026-09-14"])
    local = rows.assign(day=days.tz_localize("America/Santiago", nonexistent="shift_forward"))
    assert rolling_unit_bias(local, **names).tolist() == [1, 1, 2]

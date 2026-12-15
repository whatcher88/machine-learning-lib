"""Unit correction needs observed quantities only during its independent fit."""

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib import Predictions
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

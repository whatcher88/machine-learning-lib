"""A forecast made elsewhere goes through the same scoring as a trained model."""

import numpy as np
import pandas as pd
import pytest
from test_parity import restore

from machine_learning_lib import Batch
from machine_learning_lib.pipeline import build_pipeline
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, TrainerSpec

POLICY = TrainerSpec(seed=1, optimize="rmse", direction="min")


def fitted(X=None):
    X = pd.DataFrame({"forecast": [np.nan, 1.0]}) if X is None else X
    model = build_pipeline(PipelineSpec(ComponentSpec("finished_forecast")), problem="regression")
    batch = Batch(X, pd.Series([3.0, 9.0], index=X.index))
    return Trainer(POLICY).fit(model, batch).pipeline


def test_returns_its_column_before_and_after_saving():
    rows = pd.DataFrame({"forecast": [0.0, 2.5, 7.0]}, index=["x", "y", "z"])
    model = fitted()
    for each in (model, restore(model)):
        assert each.predict(rows).value.tolist() == [0.0, 2.5, 7.0]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.1])
def test_an_empty_or_negative_forecast_is_an_error(bad):
    with pytest.raises(ValueError, match="1 rows without a forecast"):
        fitted().predict(pd.DataFrame({"forecast": [1.0, bad]}))


def test_takes_exactly_one_column():
    with pytest.raises(ValueError, match="one column"):
        fitted(pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]}))

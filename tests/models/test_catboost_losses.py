"""Losses for units: many zeros and small sales, and a few large ones."""

import json

import numpy as np
import pandas as pd
import pytest
from test_parity import restore

from machine_learning_lib import Batch
from machine_learning_lib.pipeline import build_pipeline
from machine_learning_lib.pipeline.estimators.catboost import CatBoostRegressor
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, TrainerSpec

POLICY = TrainerSpec(seed=3, optimize="rmse", direction="min")
SIZE = {"iterations": 30, "depth": 3, "learning_rate": 0.2}


@pytest.fixture
def rows():
    random = np.random.default_rng(0)
    X = pd.DataFrame({"last": random.poisson(2, 400), "price": random.uniform(1, 9, 400)})
    return X.astype(float), pd.Series(random.poisson(X["last"] * 1.5 + 0.2), dtype=float)


def fit(rows, **parameters):
    pytest.importorskip("catboost")
    spec = PipelineSpec(ComponentSpec("catboost_regressor", {**SIZE, **parameters}))
    model = build_pipeline(spec, problem="regression")
    return Trainer(POLICY).fit(model, Batch(*rows)).pipeline


def native(X, y, loss):
    from catboost import CatBoostRegressor as Native

    options = {"random_seed": 3, "thread_count": 1, "verbose": False, "allow_writing_files": False}
    return Native(loss_function=loss, **SIZE, **options).fit(X, y)


def test_tweedie_predicts_units(rows):
    X, y = rows
    model = fit(rows, loss_function="tweedie", variance_power=1.3)
    expected = native(X, y, "Tweedie:variance_power=1.3").predict(X, prediction_type="Exponent")
    for each in (model, restore(model)):
        np.testing.assert_allclose(each.predict(X).value, expected)
    assert model.predict(X).value.sum() == pytest.approx(y.sum(), rel=0.05)


def test_log_target_learns_logs_and_predicts_units(rows):
    X, y = rows
    model = fit(rows, loss_function="mae", log_target=True)
    expected = np.expm1(native(X, np.log1p(y), "MAE").predict(X))
    for each in (model, restore(model)):
        np.testing.assert_allclose(each.predict(X).value, expected)


def test_default_model_is_unchanged(rows):
    X, y = rows
    model = fit(rows)
    np.testing.assert_allclose(model.predict(X).value, native(X, y, "RMSE").predict(X))
    assert model.estimator._saved_parameters() == {**SIZE, "loss_function": "rmse"}
    json.dumps(model.estimator._saved_parameters())


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"loss_function": "tweedie", "variance_power": 2.0}, "between 1 and 2"),
        ({"loss_function": "rmse", "variance_power": 1.3}, "tweedie"),
        ({"loss_function": "tweedie", "log_target": True}, "log_target"),
        ({"loss_function": "tweedie", "eval_metric": "rmse"}, "eval_metric"),
    ],
)
def test_settings_that_do_not_go_together(parameters, message):
    with pytest.raises(ValueError, match=message):
        CatBoostRegressor(**parameters)

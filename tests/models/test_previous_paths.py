"""Permit the exact pre-split implementation identity only for the original codec."""

from dataclasses import replace

import pytest
from test_parity import MODELS, recipe

from machine_learning_lib.pipeline.state import verify_components


@pytest.mark.parametrize(
    ("family", "module", "name"),
    [
        ("catboost", "catboost", "CatBoost"),
        ("lightgbm", "lightgbm", "LightGBM"),
        ("xgboost", "xgboost", "XGBoost"),
        ("random_forest", "sklearn.random_forest", "RandomForest"),
    ],
)
@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_pre_split_identity(family, module, name, problem):
    spec = replace(recipe(family, problem), preprocessors=())
    estimator = MODELS[family][int(problem == "regression")]
    saved = {
        "kind": "estimator",
        "name": family,
        "module": f"machine_learning_lib.pipeline.estimators.{module}",
        "qualname": name,
        "version": 1,
    }
    state = {"version": 2, "problem": problem, "components": {"estimator": saved}}
    verify_components(state, spec, {"estimator": estimator}, None)
    for changed in (
        {"version": 2},
        {"module": "consumer"},
        {"qualname": "Other"},
        {"name": "another"},
    ):
        invalid = {**state, "components": {"estimator": {**saved, **changed}}}
        with pytest.raises(ValueError, match="Unexpected implementation"):
            verify_components(invalid, spec, {"estimator": estimator}, None)

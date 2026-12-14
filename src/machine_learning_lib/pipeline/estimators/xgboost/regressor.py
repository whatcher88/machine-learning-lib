"""Single-target XGBoost regression."""

from typing import ClassVar

from machine_learning_lib import register

from .._boosting import REGRESSOR_CAPABILITIES
from .base import XGBoostEstimator


@register.estimator("xgboost_regressor", family="xgboost", dependency="xgboost")
class XGBoostRegressor(XGBoostEstimator):
    capabilities = REGRESSOR_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "regression": {"mae": "mae", "rmse": "rmse"}
    }

    def _objective(self):
        return {"objective": "reg:squarederror"}

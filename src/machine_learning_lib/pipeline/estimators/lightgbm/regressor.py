"""Single-target LightGBM regression."""

from typing import ClassVar

from machine_learning_lib import register

from .._boosting import REGRESSOR_CAPABILITIES
from .base import LightGBMEstimator


@register.estimator("lightgbm_regressor", family="lightgbm", dependency="lightgbm")
class LightGBMRegressor(LightGBMEstimator):
    capabilities = REGRESSOR_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "regression": {"mae": "l1", "rmse": "rmse"}
    }

    def _objective(self):
        return {"objective": "regression"}

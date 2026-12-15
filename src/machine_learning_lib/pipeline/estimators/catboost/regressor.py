"""Single-target CatBoost regression."""

from typing import ClassVar

from machine_learning_lib import register

from .._boosting import REGRESSOR_CAPABILITIES
from .base import CatBoostEstimator


@register.estimator("catboost_regressor", family="catboost", dependency="catboost")
class CatBoostRegressor(CatBoostEstimator):
    capabilities = REGRESSOR_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "regression": {"mae": "MAE", "rmse": "RMSE"}
    }

    def _new_model(self, **params):
        from catboost import CatBoostRegressor as Regressor

        return Regressor(loss_function="RMSE", **params)

    def _predict(self, X):
        return self._model.predict(self._pool(X), thread_count=1)

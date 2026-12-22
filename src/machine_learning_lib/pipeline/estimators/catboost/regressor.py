"""Single-target CatBoost regression."""

from typing import ClassVar, Literal

from machine_learning_lib import register

from .._boosting import REGRESSOR_CAPABILITIES, Depth, EvalMetric, Iterations, LearningRate
from .base import CatBoostEstimator


@register.estimator("catboost_regressor", family="catboost", dependency="catboost")
class CatBoostRegressor(CatBoostEstimator):
    capabilities = REGRESSOR_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "regression": {"mae": "MAE", "rmse": "RMSE"}
    }

    def __init__(
        self,
        iterations: Iterations = 100,
        depth: Depth = 6,
        learning_rate: LearningRate = 0.1,
        eval_metric: EvalMetric | None = None,
        loss_function: Literal["rmse", "mae", "RMSE", "MAE"] = "rmse",
    ):
        super().__init__(iterations, depth, learning_rate, eval_metric)
        if loss_function not in ("rmse", "mae", "RMSE", "MAE"):
            raise ValueError("Expected loss_function to be rmse or mae")
        self.loss_function = loss_function.lower()

    def _saved_parameters(self) -> dict[str, object]:
        return {**super()._saved_parameters(), "loss_function": self.loss_function}

    def _new_model(self, **params):
        from catboost import CatBoostRegressor as Regressor

        return Regressor(loss_function=self.loss_function.upper(), **params)

    def _predict(self, X):
        return self._model.predict(self._pool(X), thread_count=1)

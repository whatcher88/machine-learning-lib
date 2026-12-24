"""Single-target CatBoost regression."""

from collections.abc import Mapping
from typing import ClassVar, Literal

import numpy as np

from machine_learning_lib import register

from .._boosting import REGRESSOR_CAPABILITIES, Depth, EvalMetric, Iterations, LearningRate
from .base import CatBoostEstimator


@register.estimator("catboost_regressor", family="catboost", dependency="catboost")
class CatBoostRegressor(CatBoostEstimator):
    capabilities = REGRESSOR_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "regression": {"mae": "MAE", "rmse": "RMSE"}
    }
    later_parameters = ("variance_power", "log_target")

    def __init__(
        self,
        iterations: Iterations = 100,
        depth: Depth = 6,
        learning_rate: LearningRate = 0.1,
        eval_metric: EvalMetric | None = None,
        loss_function: Literal["rmse", "mae", "tweedie", "RMSE", "MAE"] = "rmse",
        variance_power: float | None = None,
        log_target: bool = False,
    ):
        """Tweedie suits units with many zeros. A variance_power near 1 expects fewer extremes.

        log_target learns log(1 + units) and still predicts units.
        """
        super().__init__(iterations, depth, learning_rate, eval_metric)
        settings = {
            "loss_function": loss_function,
            "variance_power": variance_power,
            "log_target": log_target,
            "eval_metric": eval_metric,
        }
        self.validate_parameters("regression", settings)
        self.loss_function = loss_function.lower()
        tweedie = self.loss_function == "tweedie"
        self.variance_power = 1.5 if tweedie and variance_power is None else variance_power
        self.log_target = log_target

    @classmethod
    def validate_parameters(cls, problem: str, parameters: Mapping[str, object]) -> None:
        super().validate_parameters(problem, parameters)
        loss = parameters.get("loss_function", "rmse")
        if loss not in ("rmse", "mae", "tweedie", "RMSE", "MAE"):
            raise ValueError("Expected loss_function to be rmse, mae or tweedie")
        power = parameters.get("variance_power")
        if loss != "tweedie":
            if power is not None:
                raise ValueError("variance_power only applies to the tweedie loss")
        elif power is not None and not 1 < power < 2:
            raise ValueError("Expected variance_power between 1 and 2")
        elif parameters.get("log_target") or parameters.get("eval_metric") is not None:
            raise ValueError("The tweedie loss cannot be combined with log_target or eval_metric")

    def _saved_parameters(self) -> dict[str, object]:
        saved = {**super()._saved_parameters(), "loss_function": self.loss_function}
        if self.variance_power is not None:
            saved["variance_power"] = self.variance_power
        if self.log_target:
            saved["log_target"] = True
        return saved

    def _target(self, batch):
        values = super()._target(batch)
        if not self.log_target:
            return values
        if (values <= -1).any():
            raise ValueError("log_target needs targets above -1")
        return np.log1p(values)

    def _new_model(self, **params):
        from catboost import CatBoostRegressor as Regressor

        loss = self.loss_function.upper()
        if self.variance_power is not None:
            loss = f"Tweedie:variance_power={self.variance_power}"
        return Regressor(loss_function=loss, **params)

    def _predict(self, X):
        # The tweedie model works on logs inside. Exponent returns units.
        kind = "Exponent" if self.loss_function == "tweedie" else "RawFormulaVal"
        values = self._model.predict(self._pool(X), prediction_type=kind, thread_count=1)
        return np.expm1(values) if self.log_target else values

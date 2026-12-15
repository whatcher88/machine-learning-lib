"""Native XGBoost objectives for ordered class probabilities."""

from typing import ClassVar

from machine_learning_lib import register

from .._boosting import CLASSIFIER_CAPABILITIES
from .base import XGBoostEstimator


@register.estimator("xgboost_classifier", family="xgboost", dependency="xgboost")
class XGBoostClassifier(XGBoostEstimator):
    capabilities = CLASSIFIER_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "binary": {"log_loss": "logloss", "auc": "auc"},
        "multiclass": {"log_loss": "mlogloss"},
    }

    def _objective(self):
        if self._layout.problem == "binary":
            return {"objective": "binary:logistic"}
        return {"objective": "multi:softprob", "num_class": len(self._layout.classes)}

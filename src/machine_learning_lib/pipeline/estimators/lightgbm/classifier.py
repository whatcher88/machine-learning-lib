"""Native LightGBM objectives for ordered class probabilities."""

from typing import ClassVar

from machine_learning_lib import register

from .._boosting import CLASSIFIER_CAPABILITIES
from .base import LightGBMEstimator


@register.estimator("lightgbm_classifier", family="lightgbm", dependency="lightgbm")
class LightGBMClassifier(LightGBMEstimator):
    capabilities = CLASSIFIER_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "binary": {"log_loss": "binary_logloss", "auc": "auc"},
        "multiclass": {"log_loss": "multi_logloss"},
    }

    def _objective(self):
        if self._layout.problem == "binary":
            return {"objective": "binary"}
        return {"objective": "multiclass", "num_class": len(self._layout.classes)}

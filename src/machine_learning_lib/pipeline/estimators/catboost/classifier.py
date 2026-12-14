"""Binary and multiclass CatBoost probabilities."""

from typing import ClassVar

from machine_learning_lib import register

from .._boosting import CLASSIFIER_CAPABILITIES
from .base import CatBoostEstimator


@register.estimator("catboost_classifier", family="catboost", dependency="catboost")
class CatBoostClassifier(CatBoostEstimator):
    capabilities = CLASSIFIER_CAPABILITIES
    eval_metrics: ClassVar[dict[str, dict[str, str]]] = {
        "binary": {"log_loss": "Logloss", "auc": "AUC:use_weights=true;hints=skip_train~false"},
        "multiclass": {"log_loss": "MultiClass"},
    }

    def _new_model(self, **params):
        from catboost import CatBoostClassifier as Classifier

        loss = {"binary": "Logloss", "multiclass": "MultiClass"}
        return Classifier(loss_function=loss[self._layout.problem], **params)

    def _predict(self, X):
        matrix = self._model.predict_proba(self._pool(X), thread_count=1)
        return matrix[:, 1] if self._layout.problem == "binary" else matrix

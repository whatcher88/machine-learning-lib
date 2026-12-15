"""Scikit-learn random forests with ordered class probabilities."""

from machine_learning_lib import register
from machine_learning_lib.types import Capabilities

from .random_forest import RandomForestEstimator


@register.estimator("random_forest_classifier", family="random_forest")
class RandomForestClassifier(RandomForestEstimator):
    capabilities = Capabilities(
        frozenset({"binary", "multiclass"}),
        frozenset({"probability", "probabilities"}),
        1,
        sample_weight=True,
        feature_importance=True,
    )

    @staticmethod
    def _native_class():
        from sklearn.ensemble import RandomForestClassifier as Classifier

        return Classifier

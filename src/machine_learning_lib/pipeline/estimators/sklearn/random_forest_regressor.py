"""Single-target scikit-learn random forest regression."""

from machine_learning_lib import register
from machine_learning_lib.types import Capabilities

from .random_forest import RandomForestEstimator


@register.estimator("random_forest_regressor", family="random_forest")
class RandomForestRegressor(RandomForestEstimator):
    capabilities = Capabilities(
        frozenset({"regression"}),
        frozenset({"value"}),
        1,
        sample_weight=True,
        feature_importance=True,
    )

    @staticmethod
    def _native_class():
        from sklearn.ensemble import RandomForestRegressor as Regressor

        return Regressor

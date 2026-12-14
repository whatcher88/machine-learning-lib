"""Seeded, weighted scikit-learn forests on encoded features."""

from typing import Annotated

from pydantic import Field

from machine_learning_lib import register
from machine_learning_lib.types import Capabilities, FitContext

from .base import SklearnEstimator

PositiveInt = Annotated[int, Field(gt=0)]


@register.estimator("random_forest")
class RandomForest(SklearnEstimator):
    capabilities = Capabilities(
        frozenset({"binary", "multiclass", "regression"}),
        frozenset({"probability", "probabilities", "value"}),
        1,
        sample_weight=True,
        feature_importance=True,
    )
    importance_method = "impurity_decrease"

    def __init__(
        self,
        n_estimators: PositiveInt = 100,
        max_depth: PositiveInt | None = None,
        min_samples_leaf: PositiveInt = 1,
    ):
        super().__init__()
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def build_estimator(self, context: FitContext):
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        model = RandomForestRegressor if context.problem == "regression" else RandomForestClassifier
        return model(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=context.seed,
            n_jobs=1,
        )

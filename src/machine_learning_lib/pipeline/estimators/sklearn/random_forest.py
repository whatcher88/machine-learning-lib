"""Seeded, weighted scikit-learn forests on encoded features."""

from abc import abstractmethod
from typing import Annotated, Self

from pydantic import Field

from machine_learning_lib.types import FitContext

from .base import SklearnEstimator

PositiveInt = Annotated[int, Field(gt=0)]


class RandomForest:
    """Unpickling target for the original joblib wrapper in verified archives."""


class RandomForestEstimator(SklearnEstimator):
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

    @staticmethod
    @abstractmethod
    def _native_class() -> type:
        """The concrete scikit-learn estimator used for fitting and replay."""

    def build_estimator(self, context: FitContext):
        return self._native_class()(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=context.seed,
            n_jobs=1,
        )

    @classmethod
    def _from_joblib(cls, adapter) -> Self:
        if type(adapter) is RandomForest:
            # The old wrapper stored the same fitted attributes under one class name.
            restored = cls()
            vars(restored).update(vars(adapter))
            adapter = restored
        adapter = super()._from_joblib(adapter)
        cls.capabilities.fields_for(adapter.problem)
        if type(adapter._model) is not cls._native_class():
            raise ValueError("Unexpected native random forest implementation")
        return adapter

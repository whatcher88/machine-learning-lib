"""Estimator capabilities, fit policy and diagnostics."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from pandas import DataFrame

from .batches import Batch
from .schemas import FeatureSchema


@dataclass(frozen=True)
class FitContext:
    seed: int
    schema: FeatureSchema
    problem: str
    class_mapping: Mapping[int | str, int] = field(default_factory=dict)
    positive_class: int | str | None = None
    stopping: Batch | None = None
    diagnostics: frozenset[str] = frozenset()
    patience: int = 10
    max_epochs: int = 20
    batch_size: int = 256
    shuffle: bool = True
    loss: str | None = None
    optimizer: str = "adamw"
    learning_rate: float = 0.001
    device: str = "cpu"


@dataclass(frozen=True)
class Capabilities:
    problems: frozenset[str]
    prediction_fields: frozenset[str]
    serializer_version: int
    sample_weight: bool = False
    categorical: bool = False
    stopping: bool = False
    training_history: bool = False
    feature_importance: bool = False
    separate_unknown: bool = False

    def fields_for(self, problem: str) -> frozenset[str]:
        """A multi-problem adapter advertises the union of its possible outputs."""
        if problem not in self.problems:
            raise ValueError(f"Estimator does not support problem {problem!r}")
        if len(self.problems) == 1:
            return self.prediction_fields
        primary = {"binary": "probability", "multiclass": "probabilities", "regression": "value"}
        return self.prediction_fields.difference(
            field for name, field in primary.items() if name != problem
        )


TrainingHistory = DataFrame
FeatureImportance = DataFrame

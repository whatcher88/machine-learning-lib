"""Fitted feature layout and prediction fields."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from pandas import DataFrame


@dataclass(frozen=True)
class FeatureSchema:
    names: tuple[str, ...]
    logical_types: Mapping[str, str]
    generated_names: tuple[str, ...]
    source_columns: Mapping[str, str]
    vocabularies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    generated_types: Mapping[str, str] = field(default_factory=dict)

    def select(self, X: DataFrame) -> DataFrame:
        """Take the model's own columns by name from a table that may hold others."""
        if missing := [name for name in self.names if name not in X]:
            raise ValueError(f"Missing features: {missing}")
        selected = X[list(self.names)]
        if len(selected.columns) != len(self.names):
            raise ValueError("Expected each feature once")
        return selected

    @property
    def numeric_width(self) -> int:
        return sum(
            self.generated_types.get(name, self.logical_types.get(name)) in ("numeric", "boolean")
            for name in self.generated_names
        )


@dataclass(frozen=True)
class PredictionSchema:
    problem: str
    fields: tuple[str, ...]
    classes: tuple[int | str, ...] = ()
    positive_class: int | str | None = None
    units: str | None = None
    scale: str = "original"
    calibrated: bool = False

"""Fitted feature layout and prediction fields."""

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureSchema:
    names: tuple[str, ...]
    logical_types: Mapping[str, str]
    generated_names: tuple[str, ...]
    source_columns: Mapping[str, str]
    vocabularies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    generated_types: Mapping[str, str] = field(default_factory=dict)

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

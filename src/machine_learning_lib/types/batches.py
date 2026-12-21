"""Keyed rows, training partitions and prediction outputs."""

from dataclasses import dataclass

import numpy as np
from pandas import DataFrame, Index, Series


def _check_frame(frame: DataFrame) -> None:
    if not frame.index.is_unique:
        raise ValueError("Expected unique row keys")
    if not frame.columns.is_unique:
        raise ValueError("Expected unique field names")


def validate_numeric_target(target: Series) -> None:
    if target.dtype.kind not in "iuf" or target.isna().any() or not np.isfinite(target).all():
        raise ValueError("Expected a finite numeric target for every row")


@dataclass(frozen=True)
class Batch:
    """All inputs use X's index as their ordered row keys, including composite keys."""

    X: DataFrame
    y: Series | None = None
    sample_weight: Series | None = None
    context: DataFrame | None = None
    inference_context: DataFrame | None = None
    source_keys: Series | None = None

    @property
    def keys(self) -> Index:
        return self.X.index

    def __post_init__(self) -> None:
        for name in ("X", "context", "inference_context"):
            values = getattr(self, name)
            if isinstance(values, Series):
                column = values.name if values.name is not None else "column"
                raise TypeError(
                    f"{name} must be a DataFrame, got a Series. For one column, select it "
                    f"with double brackets, rows[[{column!r}]], or call .to_frame()"
                )
        _check_frame(self.X)
        for name in ("y", "sample_weight", "context", "inference_context", "source_keys"):
            values = getattr(self, name)
            if values is not None and not self.keys.equals(values.index):
                raise ValueError(f"{name} must match feature keys in order")


@dataclass(frozen=True)
class TrainingData:
    train: Batch
    validation: Batch | None = None
    calibration: Batch | None = None
    correction: Batch | None = None
    stopping: Batch | None = None


@dataclass(frozen=True)
class Predictions:
    """Named outputs share one index. Binary probability refers to the positive class."""

    fields: DataFrame
    probabilities: DataFrame | None = None

    def __post_init__(self) -> None:
        _check_frame(self.fields)
        if self.probabilities is not None:
            _check_frame(self.probabilities)
            if not self.keys.equals(self.probabilities.index):
                raise ValueError("Class probabilities must match prediction keys in order")

    @property
    def keys(self) -> Index:
        return self.fields.index

    @property
    def probability(self) -> Series:
        return self.fields["probability"]

    @property
    def value(self) -> Series:
        return self.fields["value"]

    def check_keys(self, batch: Batch) -> None:
        if not self.keys.equals(batch.keys):
            raise ValueError("Predictions must match batch keys in order")

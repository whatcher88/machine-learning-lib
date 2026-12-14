"""Prediction interface and task, evaluation and run results."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from pandas import DataFrame

from .batches import Predictions

Tables = Mapping[str, DataFrame]
Diagnostics = Mapping[str, object]


class Pipeline(Protocol):
    def predict(self, X: DataFrame, *, context: DataFrame | None = None) -> Predictions: ...


@dataclass(frozen=True)
class Report:
    scalars: Mapping[str, float]
    tables: Tables = field(default_factory=dict)
    counts: Mapping[str, int] = field(default_factory=dict)
    undefined: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskResult:
    metrics: Mapping[str, float]
    tables: Tables = field(default_factory=dict)
    diagnostics: Diagnostics = field(default_factory=dict)
    selected_point: str | None = None
    model: Pipeline | None = None
    schema_version: int = 1


@dataclass(frozen=True)
class Artifact:
    format: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class RunResult:
    run_id: str
    request_id: str
    project_name: str
    template: str
    task: str
    profile: str
    backend: str
    status: str
    metrics: Mapping[str, float]
    artifacts: Mapping[str, Artifact]
    table: Callable[[str], DataFrame] = field(repr=False, compare=False)
    model_uri: str | None = None
    selected_point: str | None = None
    diagnostics: Diagnostics = field(default_factory=dict)

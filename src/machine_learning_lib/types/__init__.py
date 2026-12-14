"""Shared records for configuration, training, prediction and results."""

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pandas import DataFrame, Index, Series

Direction = Literal["min", "max"]
Tables = Mapping[str, DataFrame]
Diagnostics = Mapping[str, object]


@dataclass(frozen=True)
class DatasetSpec:
    """Resolved local snapshot and forward split. Periods remain expressions."""

    source: str
    uri: Path
    key: tuple[str, ...]
    features: tuple[str, ...]
    context: tuple[str, ...]
    label_condition: str | None
    horizon_days: int
    train_period: str
    test_period: str
    split_method: str
    time_col: str | None
    validation_start: str | None
    filters: tuple[str, ...] = ()
    label_column: str | None = None
    inference_context: tuple[str, ...] = ()
    label_kind: Literal["numeric", "class"] = "numeric"
    outcomes_through: str | None = None
    weight_column: str | None = None
    outcomes: tuple[str, ...] = ()
    source_parameters: Mapping[str, object] = field(default_factory=dict)
    processors: tuple["ComponentSpec", ...] = ()
    validation_size: float | None = None
    stratify: bool = False
    split_seed: int = 0
    group_column: str | None = None
    validation_condition: str | None = None
    availability_column: str | None = None
    eval_filters: tuple[str, ...] = ()
    scoring_weight_column: str | None = None

    @property
    def parameters(self) -> Mapping[str, object]:
        return self.source_parameters


class _Parameters(Mapping):
    """Snapshot constructor inputs. Each component receives private nested values."""

    def __init__(self, values):
        self._data = deepcopy(dict(values))

    def __getitem__(self, key):
        return deepcopy(self._data[key])

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __deepcopy__(self, memo):
        return deepcopy(self._data, memo)


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "parameters", _Parameters(self.parameters))


@dataclass(frozen=True)
class PreprocessorSpec:
    columns: tuple[str, ...]
    steps: tuple[ComponentSpec, ...]


@dataclass(frozen=True)
class PipelineSpec:
    estimator: ComponentSpec
    postprocessors: tuple[ComponentSpec, ...] = ()
    preprocessors: tuple[PreprocessorSpec, ...] = ()
    calibration: ComponentSpec | None = None
    inference_context: tuple[str, ...] = ()
    classes: tuple[int | str, ...] = ()
    positive_class: int | str | None = None
    units: str | None = None
    scale: str = "original"


@dataclass(frozen=True)
class TrainerSpec:
    seed: int
    optimize: str
    direction: Direction
    train_filters: tuple[str, ...] = ()
    sampling: ComponentSpec | None = None
    gap_days: int = 0
    inner_validation_days: int = 0
    calibration_days: int = 0
    correction_days: int = 0
    patience: int = 10
    max_epochs: int = 20
    batch_size: int = 256
    shuffle: bool = True
    loss: str | None = None
    optimizer: str = "adamw"
    learning_rate: float = 0.001
    device: str = "cpu"
    tie_break: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskOptions:
    score_on: Literal["validation", "test"] = "test"
    outputs: Mapping[str, bool | str | dict[str, object]] = field(default_factory=dict)
    parameters: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedRequest:
    request_id: str
    project_name: str
    model_name: str
    profile: str
    backend: str
    resources: Mapping[str, int | str]
    components_package: str | None
    problem: str
    dataset: DatasetSpec
    pipeline: PipelineSpec
    trainer: TrainerSpec
    evaluation: tuple[ComponentSpec, ...]
    options: TaskOptions
    task: str = "train"
    schema_version: int = 1
    segments: tuple[str, ...] | dict[str, dict[str, str]] | None = None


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


class ModelWriter(Protocol):
    def write_bytes(self, name: str, data: bytes) -> None: ...


class ModelReader(Protocol):
    def read_bytes(self, name: str) -> bytes: ...


class VerifiedArchive(ModelReader, Protocol):
    """Bundle supplies this view only after checking trust and member integrity."""

    @property
    def sha256(self) -> str: ...

    @property
    def manifest(self) -> Mapping[str, object]: ...

    @property
    def data(self) -> bytes: ...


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

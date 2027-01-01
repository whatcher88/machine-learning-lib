"""Resolved data, training policy and task inputs."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .components import ComponentSpec, PipelineSpec

Direction = Literal["min", "max"]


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
    train_period: str | None
    test_period: str | None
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
    validation_size: float | None = None
    stratify: bool = False
    split_seed: int = 0
    group_column: str | None = None
    validation_condition: str | None = None
    availability_column: str | None = None
    eval_filters: tuple[str, ...] = ()
    scoring_weight_column: str | None = None
    label_definition: str | None = None
    label_dtype: Literal["bool", "int", "float"] | None = None

    @property
    def parameters(self) -> Mapping[str, object]:
        return self.source_parameters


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
    name: str | None = None


@dataclass(frozen=True)
class TaskOptions:
    score_on: Literal["validation", "test"] = "test"
    outputs: Mapping[str, bool | str | dict[str, object]] = field(default_factory=dict)
    parameters: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class BoardSpec:
    """What a leaderboard fixes for every entry: its rows and its metrics."""

    name: str
    version: int
    uri: str  # The Parquet file: an absolute path, or an s3:// address.
    key: tuple[str, ...]
    label: str  # The column with the answer.
    label_dtype: Literal["bool", "int", "float"]
    primary: str
    test: str  # The condition of the test rows.
    validation: str | None = None  # None when the dataset has no validation rows.
    where: str | None = None  # The rows that count for the metrics. None counts all.
    tie_break: tuple[str, ...] = ()
    auxiliary: tuple[str, ...] = ()
    segments: tuple[tuple[str, str], ...] = ()  # A name and a condition on the rows of each one.

    @property
    def metrics(self) -> tuple[str, ...]:
        """The primary metric, then the tie-breaks, then the auxiliary ones."""
        return (self.primary, *self.tie_break, *self.auxiliary)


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
    board: BoardSpec | None = None

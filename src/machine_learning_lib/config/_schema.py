"""YAML shapes supported by the local training request."""

from datetime import date
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from ..types import Direction

Text = Annotated[str, StringConstraints(min_length=1, strip_whitespace=True)]
Names = Annotated[list[Text], Field(min_length=1)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Components(Schema):
    package: Text

    @field_validator("package")
    @classmethod
    def import_path(cls, value: str) -> str:
        if not all(part.isidentifier() for part in value.split(".")):
            raise ValueError("expected a dotted Python package name")
        return value


class Local(Schema):
    backend: Literal["local"]
    workers: PositiveInt = 1


class SageMaker(Schema):
    backend: Literal["sagemaker"]
    instance_type: Text
    instance_count: PositiveInt
    image: Text
    timeout_seconds: PositiveInt


class Results(Schema):
    provider: Literal["duckdb"] = "duckdb"
    path: Text = ".ml/results.duckdb"


class Tracking(Schema):
    provider: Literal["wandb"]
    required: bool = False


class Marker(Schema):
    project_name: Text
    templates: Text = "templates"
    profiles: dict[Text, Annotated[Local | SageMaker, Field(discriminator="backend")]] = Field(
        min_length=1
    )
    components: Components | None = None
    results: Results = Field(default_factory=Results)
    leaderboards: Text = "leaderboards"
    tracking: Tracking | None = None


class Component(Schema):
    name: Text
    parameters: dict[Text, JsonValue] = Field(default_factory=dict)


class Source(Component):
    uri: Text | None = None


class Calibration(Component):
    fit_on: Literal["calibration"] = "calibration"
    window_days: PositiveInt | None = None
    scope: Literal["global"] = "global"


class Label(Schema):
    condition: Text | None = None
    column: Text | None = None
    horizon_days: NonNegativeInt
    classes: list[str | int] | None = None
    positive_class: str | int | None = None
    units: Text | None = None
    scale: Text = "original"


class Split(Schema):
    method: Literal["time_based", "random", "grouped", "stratified", "preassigned"]
    time_col: Text | None = None
    validation_start: str | None = None
    validation_size: Annotated[float, Field(gt=0, lt=1)] | None = None
    validation_condition: Text | None = None
    group_column: Text | None = None
    stratify: bool = False
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 0

    @field_validator("validation_start")
    @classmethod
    def iso_date(cls, value: str | None) -> str | None:
        return date.fromisoformat(value).isoformat() if value is not None else None


class Dataset(Schema):
    source: Source
    processors: list[Component] | None = None
    availability_column: Text | None = None
    scoring_weight_column: Text | None = None
    key: Names
    features: Names
    context: list[Text] | None = None
    inference_context: list[Text] | None = None
    weight_column: Text | None = None
    outcomes: Names | None = None
    outcomes_through: Text | None = None
    label: Label
    train_period: Text
    test_period: Text
    split: Split
    filters: list[Text] | None = None

    @field_validator("key", "features", "context", "inference_context")
    @classmethod
    def unique_columns(cls, names):
        if names and len(set(names)) != len(names):
            raise ValueError("expected distinct column names")
        return names


class ColumnGroup(Schema):
    columns: Names
    steps: Annotated[list[Component], Field(min_length=1)]


class Pipeline(Schema):
    preprocessors: list[ColumnGroup] | None = None
    calibration: Calibration | None = None
    estimator: Component
    postprocessors: list[Component] | None = None


class Strategy(Schema):
    optimize: Text
    direction: Direction | None = None


class Filters(Schema):
    eval: list[Text] = Field(default_factory=list)
    train: list[Text] = Field(default_factory=list)


class Trainer(Schema):
    gap_days: NonNegativeInt = 0
    inner_validation_days: NonNegativeInt = 0
    calibration_days: NonNegativeInt = 0
    correction_days: NonNegativeInt = 0
    filters: Filters = Field(default_factory=Filters)
    sampling: Component | None = None
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    strategy: Strategy


class Metric(Component):
    input: Text | None = None
    direction: Direction | None = None


class Evaluation(Schema):
    metrics: list[Metric] = Field(min_length=1)


class Importance(Schema):
    method: Literal["native"] = "native"
    scope: Literal["selected", "all"] = "selected"
    top_k: PositiveInt | None = None


class Outputs(Schema):
    predictions: bool = False
    training_history: bool | Literal["all", "selected"] = False
    feature_importance: bool | Importance = False
    segments: bool = False
    table_format: Literal["csv", "parquet"] = "parquet"

    @model_validator(mode="after")
    def normalize(self):
        if self.training_history is True:
            self.training_history = "selected"
        if self.feature_importance is True:
            self.feature_importance = Importance()
        return self


class Options(Schema):
    score_on: Literal["test", "validation"] = "test"
    outputs: Outputs = Field(default_factory=Outputs)
    parameters: dict[Text, JsonValue] = Field(default_factory=dict)


class Recipe(Schema):
    problem: Text
    dataset: Dataset
    pipeline: Pipeline
    trainer: Trainer
    evaluation: Evaluation


class Leaderboard(Schema):
    name: Text
    enabled: bool = True


class Template(Recipe):
    schema_version: Annotated[int, Field(ge=1, le=1)] = 1
    model_name: Text
    profile: Text
    tasks: dict[Text, dict] = Field(default_factory=dict)
    leaderboard: Leaderboard | None = None

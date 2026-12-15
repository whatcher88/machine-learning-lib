"""YAML shapes for project training requests."""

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
    device: Literal["cpu", "cuda", "mps"] | None = None


class SageMaker(Schema):
    backend: Literal["sagemaker"]
    instance_type: Text
    instance_count: PositiveInt
    image: Text
    timeout_seconds: PositiveInt
    region: Text
    role_arn: Annotated[Text, Field(pattern=r"^arn:aws(-cn|-us-gov)?:iam::[0-9]{12}:role/[A-Za-z0-9+=,.@_/-]+$")]
    s3_prefix: Text
    max_concurrent_jobs: PositiveInt
    device: Literal["cpu", "cuda"] = "cpu"


class Image(Schema):
    base: Text
    repository: Text
    receipt: Text | None = None


class Results(Schema):
    provider: Literal["duckdb"] = "duckdb"
    path: Text = ".ml/results.duckdb"


class Tracking(Schema):
    provider: Literal["wandb"]
    entity: Text | None = None
    required: bool = False
    secret_arn: Annotated[
        Text,
        Field(
            pattern=(
                r"^arn:aws(-cn|-us-gov)?:secretsmanager:[a-z0-9-]+:[0-9]{12}:"
                r"secret:[A-Za-z0-9/_+=.@-]+$"
            )
        ),
    ] | None = None


class Marker(Schema):
    images: dict[Text, Image] = Field(default_factory=dict)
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
    scope: Literal["global", "by_dimension"] = "global"
    dimension: Text | None = None
    min_positives: PositiveInt | None = None
    min_negatives: PositiveInt | None = None
    fallback: Literal["global"] | None = None


class Postprocessing(Component):
    fit_on: Literal["correction"] | None = None
    window_days: PositiveInt | None = None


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
    postprocessors: list[Postprocessing] | None = None


class Strategy(Schema):
    optimize: Text
    direction: Direction | None = None
    tie_break: list[Text] = Field(default_factory=list)


class Filters(Schema):
    eval: list[Text] = Field(default_factory=list)
    train: list[Text] = Field(default_factory=list)


class Optimizer(Schema):
    name: Literal["adamw", "adam", "sgd"] = "adamw"
    lr: Annotated[float, Field(gt=0)] = 0.001


class Optimization(Schema):
    loss: Text | None = None
    optimizer: Optimizer = Field(default_factory=Optimizer)


class Loader(Schema):
    batch_size: PositiveInt = 256
    shuffle: bool = True


class Trainer(Schema):
    name: Text | None = None
    patience: PositiveInt = 10
    max_epochs: PositiveInt = 20
    optimization: Optimization = Field(default_factory=Optimization)
    loader: Loader = Field(default_factory=Loader)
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
    policy: Literal["nearest"] | None = None


Conditions = Annotated[dict[Text, Text], Field(min_length=1)]
Segments = Names | Annotated[dict[Text, Conditions], Field(min_length=1)]


class SegmentReport(Schema):
    segments: Segments


class Evaluation(Schema):
    metrics: list[Metric] = Field(min_length=1)
    segments: Segments | None = None
    weight_by: Text | None = None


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
    log_to_leaderboard: bool | None = None
    score_on: Literal["test", "validation"] = "test"
    outputs: Outputs = Field(default_factory=Outputs)
    parameters: dict[Text, JsonValue] = Field(default_factory=dict)


class CrossValidation(Options):
    score_on: Literal["test"] = "test"
    folds: Annotated[int, Field(ge=2)]
    splitter: Literal["forward_time", "random", "stratified", "grouped"]
    gap_days: NonNegativeInt = 0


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

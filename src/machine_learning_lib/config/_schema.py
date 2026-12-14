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


class Source(Schema):
    name: Literal["parquet"]
    uri: Text


class Label(Schema):
    condition: Text
    horizon_days: NonNegativeInt


class Split(Schema):
    method: Literal["time_based"]
    time_col: Text
    validation_start: str

    @field_validator("validation_start")
    @classmethod
    def iso_date(cls, value: str) -> str:
        return date.fromisoformat(value).isoformat()


class Dataset(Schema):
    source: Source
    key: Names
    features: Names
    context: list[Text] | None = None
    label: Label
    train_period: Text
    test_period: Text
    split: Split
    filters: list[Text] | None = None

    @field_validator("key", "features", "context")
    @classmethod
    def unique_columns(cls, names):
        if names and len(set(names)) != len(names):
            raise ValueError("expected distinct column names")
        return names


class Component(Schema):
    name: Text
    parameters: dict[Text, JsonValue] = Field(default_factory=dict)


class Pipeline(Schema):
    estimator: Component
    postprocessors: list[Component] | None = None


class Strategy(Schema):
    optimize: Text
    direction: Direction | None = None


class Trainer(Schema):
    seed: Annotated[int, Field(ge=0, lt=2**32)]
    strategy: Strategy


class Metric(Component):
    input: Text | None = None
    direction: Direction | None = None


class Evaluation(Schema):
    metrics: list[Metric] = Field(min_length=1)


class Options(Schema):
    score_on: Literal["test", "validation"] = "test"
    outputs: dict[Literal["predictions", "training_history", "feature_importance", "segments"], bool] = (
        Field(default_factory=dict)
    )


class Recipe(Schema):
    problem: Literal["binary"]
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

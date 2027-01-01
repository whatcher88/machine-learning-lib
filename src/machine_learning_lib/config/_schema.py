"""YAML shapes for project training requests."""

from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pandas import DataFrame
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    InstanceOf,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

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
    project: Text | None = None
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


class Model(Schema):
    """What one model folder sets for itself when several share mlproject.yaml."""

    project_name: Text
    s3_folder: Text | None = None


class Models(Schema):
    models: dict[Text, Model] = Field(min_length=1)

    @field_validator("models")
    @classmethod
    def separate_projects(cls, models):
        if len({model.project_name for model in models.values()}) != len(models):
            raise ValueError("expected distinct project names")
        return models


class Component(Schema):
    name: Text
    parameters: dict[Text, JsonValue] = Field(default_factory=dict)


class Source(Component):
    """A prepared snapshot with optional, disjoint row assignments.

    Omit train to use all filtered rows outside validation and test. An
    explicit train condition can leave otherwise eligible rows unassigned.
    """

    name: Text = "parquet"
    rows: SkipJsonSchema[InstanceOf[DataFrame] | None] = Field(default=None, exclude=True, repr=False)
    uri: Text | None = None
    train: Text | None = None
    validation: Text | None = None
    test: Text | None = None

    @model_validator(mode="before")
    @classmethod
    def infer_reader(cls, value):
        if isinstance(value, dict) and "name" not in value:
            if value.get("rows") is not None:
                return {**value, "name": "frame"}
            params = value.get("parameters")
            if isinstance(params, dict) and "database" in params:
                return {**value, "name": "duckdb"}
        return value

    @field_validator("uri", mode="before")
    @classmethod
    def path_string(cls, value):
        return str(value) if isinstance(value, Path) else value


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
    """A column or a row-local expression with an explicit result type."""

    definition: Text
    dtype: Literal["bool", "int", "float"]


class LegacyLabel(Schema):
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


class DatasetConfig(Schema):
    """A dataset declaration shared by Python and project templates."""

    source: Source
    availability_column: Text | None = None
    key: Names
    features: Names
    context: list[Text] | None = None
    label: Label
    split: Split | None = None
    filters: list[Text] | None = None

    @classmethod
    def from_yaml(cls, path: str | Path):
        """Read just the dataset, resolving paths from the project or YAML directory."""
        from ._yaml import load_template
        from .discovery import find_marker

        document = load_template(Path(path).expanduser())
        key = "dataset" if "dataset" in document.data else ""
        config = document.validate(cls, key=key)
        root = next(
            (p for p in document.path.parents if find_marker(p)),
            document.path.parent,
        )
        source = config.source
        if source.uri is not None:
            source.uri = str((root / source.uri).resolve())
        if source.name == "duckdb" and isinstance(source.parameters.get("database"), str):
            source.parameters["database"] = str((root / source.parameters["database"]).resolve())
        return config

    @field_validator("key", "features", "context", "inference_context", check_fields=False)
    @classmethod
    def unique_columns(cls, names):
        if names and len(set(names)) != len(names):
            raise ValueError("expected distinct column names")
        return names


class Dataset(DatasetConfig):
    """Template compatibility for previously authored targets and availability rules."""

    label: Label | LegacyLabel
    inference_context: list[Text] | None = None
    outcomes: Names | None = None
    outcomes_through: Text | None = None

    @field_validator("label", mode="before")
    @classmethod
    def parse_label(cls, value):
        # Validate partial parents against their own format. Errors from the
        # other union branch would treat valid fields as unknown settings.
        if isinstance(value, dict):
            schema = Label if value.keys() & {"definition", "dtype"} else LegacyLabel
            return schema.model_validate(value)
        return value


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
    weight_by: Text | None = None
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
    # A folder with its own leaderboard.yaml names it for every config.
    name: Text | None = None
    enabled: bool = True


class Template(Recipe):
    schema_version: Annotated[int, Field(ge=1, le=1)] = 1
    model_name: Text
    profile: Text
    tasks: dict[Text, dict] = Field(default_factory=dict)
    leaderboard: Leaderboard | None = None

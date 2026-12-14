"""Public interfaces for project components."""

from . import register
from ._public import resolve_export as __getattr__  # noqa: F401 - package attribute hook
from .contracts import (
    Calibrator,
    DatasetSource,
    Estimator,
    Evaluator,
    LearnedPostprocessor,
    Postprocessor,
    Preprocessor,
    Task,
    TaskContext,
)
from .evaluation import EvaluationReport, Metric, PipelineEvaluator
from .pipeline import (
    BasePipeline,
    BinaryPipeline,
    ColumnGroup,
    MulticlassPipeline,
    RegressionPipeline,
)
from .pipeline.calibrators import Platt
from .pipeline.estimators.catboost import CatBoostClassifier, CatBoostRegressor
from .pipeline.estimators.lightgbm import LightGBMClassifier, LightGBMRegressor
from .pipeline.estimators.sklearn import (
    LinearRegression,
    LogisticRegression,
    RandomForestClassifier,
    RandomForestRegressor,
)
from .pipeline.estimators.torch import FTTransformer, TabularMLP
from .pipeline.estimators.xgboost import XGBoostClassifier, XGBoostRegressor
from .pipeline.postprocessors import Threshold, UnitBias
from .pipeline.preprocessors import (
    ConstantImputer,
    Imputer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RareCategories,
    StandardScaler,
)
from .pipeline.standalone import load_pipeline, save_pipeline
from .training import FitResult, RandomOverSampler, RandomUnderSampler, Sampler, Trainer
from .types import Batch, Predictions, Report, RunResult, TaskResult

__all__ = [
    "BasePipeline",
    "Batch",
    "BinaryPipeline",
    "Calibrator",
    "CatBoostClassifier",
    "CatBoostRegressor",
    "ColumnGroup",
    "ConstantImputer",
    "DatasetSource",
    "Estimator",
    "EvaluationReport",
    "Evaluator",
    "FTTransformer",
    "FitResult",
    "Imputer",
    "LearnedPostprocessor",
    "LightGBMClassifier",
    "LightGBMRegressor",
    "LinearRegression",
    "LogisticRegression",
    "Metric",
    "MinMaxScaler",
    "MulticlassPipeline",
    "OneHotEncoder",
    "OrdinalEncoder",
    "PipelineEvaluator",
    "Platt",
    "Postprocessor",
    "Predictions",
    "Preprocessor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RandomOverSampler",
    "RandomUnderSampler",
    "RareCategories",
    "RegressionPipeline",
    "Report",
    "RunResult",
    "Sampler",
    "StandardScaler",
    "TabularMLP",
    "Task",
    "TaskContext",
    "TaskResult",
    "Threshold",
    "Trainer",
    "UnitBias",
    "XGBoostClassifier",
    "XGBoostRegressor",
    "components",
    "export",
    "get_run",
    "inspect_run",
    "load",
    "load_pipeline",
    "project",
    "register",
    "resolve",
    "run",
    "save_pipeline",
    "validate",
]

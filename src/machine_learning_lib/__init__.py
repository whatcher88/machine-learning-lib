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
    BinaryClassification,
    BinaryPipeline,
    ColumnGroup,
    MulticlassClassification,
    MulticlassPipeline,
    Pipeline,
    Regression,
    RegressionPipeline,
)
from .pipeline.standalone import load_pipeline, save_pipeline
from .training import FitResult, Sampler, Trainer
from .types import Batch, Predictions, Report, RunResult, TaskResult

__all__ = [
    "BasePipeline",
    "Batch",
    "BinaryClassification",
    "BinaryPipeline",
    "Calibrator",
    "ColumnGroup",
    "DatasetSource",
    "Estimator",
    "EvaluationReport",
    "Evaluator",
    "FitResult",
    "LearnedPostprocessor",
    "Metric",
    "MulticlassClassification",
    "MulticlassPipeline",
    "Pipeline",
    "PipelineEvaluator",
    "Postprocessor",
    "Predictions",
    "Preprocessor",
    "Regression",
    "RegressionPipeline",
    "Report",
    "RunResult",
    "Sampler",
    "Task",
    "TaskContext",
    "TaskResult",
    "Trainer",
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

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
from .types import Batch, Predictions, Report, RunResult, TaskResult

__all__ = [
    "Batch",
    "Calibrator",
    "DatasetSource",
    "Estimator",
    "Evaluator",
    "LearnedPostprocessor",
    "Postprocessor",
    "Predictions",
    "Preprocessor",
    "Report",
    "RunResult",
    "Task",
    "TaskContext",
    "TaskResult",
    "components",
    "export",
    "get_run",
    "inspect_run",
    "load",
    "project",
    "register",
    "resolve",
    "run",
    "validate",
]

"""Public interfaces for project components."""

from . import register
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


# Keep runtime, storage and framework modules out of component-only imports.
def __getattr__(name):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)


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

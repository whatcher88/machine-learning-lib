"""Registered CV experiments and their YAML resolver."""

from .adversarial_validation import AdversarialValidationTask
from .feature_selection import FeatureSelectionTask
from .learning_curves import (
    LearningCurvesTask,
    TimeLearningCurvesTask,
    experiment_dataset,
)
from .options import TaskSettings, resolve_experiment_options, uses_task_settings
from .tune import TuneTask
from .validation_curves import ValidationCurvesTask

__all__ = [
    "AdversarialValidationTask",
    "FeatureSelectionTask",
    "LearningCurvesTask",
    "TaskSettings",
    "TimeLearningCurvesTask",
    "TuneTask",
    "ValidationCurvesTask",
    "experiment_dataset",
    "resolve_experiment_options",
    "uses_task_settings",
]

"""Shared records for configuration, training, prediction and results."""

from .artifacts import ModelReader, ModelWriter, VerifiedArchive
from .batches import Batch, Predictions, TrainingData, validate_numeric_target
from .components import ComponentSpec, PipelineSpec, PreprocessorSpec
from .estimators import Capabilities, FeatureImportance, FitContext, TrainingHistory
from .requests import DatasetSpec, Direction, ResolvedRequest, TaskOptions, TrainerSpec
from .results import (
    Artifact,
    Diagnostics,
    Headline,
    Pipeline,
    Report,
    RunResult,
    Tables,
    TaskResult,
)
from .schemas import FeatureSchema, PredictionSchema

__all__ = [
    "Artifact",
    "Batch",
    "Capabilities",
    "ComponentSpec",
    "DatasetSpec",
    "Diagnostics",
    "Direction",
    "FeatureImportance",
    "FeatureSchema",
    "FitContext",
    "Headline",
    "ModelReader",
    "ModelWriter",
    "Pipeline",
    "PipelineSpec",
    "PredictionSchema",
    "Predictions",
    "PreprocessorSpec",
    "Report",
    "ResolvedRequest",
    "RunResult",
    "Tables",
    "TaskOptions",
    "TaskResult",
    "TrainerSpec",
    "TrainingData",
    "TrainingHistory",
    "VerifiedArchive",
    "validate_numeric_target",
]

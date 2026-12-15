"""Combine registered scalar metrics and business evaluators on one scored population."""

from .definitions import Metric, metric_definitions
from .pipeline import EvaluationReport, PipelineEvaluator
from .scoring import evaluate
from .segments import segment_digest, segment_schema, validate_segments

__all__ = [
    "EvaluationReport",
    "Metric",
    "PipelineEvaluator",
    "evaluate",
    "metric_definitions",
    "segment_digest",
    "segment_schema",
    "validate_segments",
]

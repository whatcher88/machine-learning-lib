"""Combine registered scalar metrics and business evaluators on one scored population."""

from .definitions import Metric, metric_definitions
from .entry import (
    board_rows,
    saved_predictions,
    score_entry,
    segment_columns,
    segment_definition,
)
from .pipeline import EvaluationReport, PipelineEvaluator
from .scoring import evaluate
from .segments import segment_digest, segment_schema, validate_segments

__all__ = [
    "EvaluationReport",
    "Metric",
    "PipelineEvaluator",
    "board_rows",
    "evaluate",
    "metric_definitions",
    "saved_predictions",
    "score_entry",
    "segment_columns",
    "segment_definition",
    "segment_digest",
    "segment_schema",
    "validate_segments",
]

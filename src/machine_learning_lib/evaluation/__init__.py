"""Combine registered scalar metrics and business evaluators on one scored population."""

from .definitions import metric_definitions
from .scoring import evaluate
from .segments import segment_digest, segment_schema, validate_segments

__all__ = [
    "evaluate",
    "metric_definitions",
    "segment_digest",
    "segment_schema",
    "validate_segments",
]

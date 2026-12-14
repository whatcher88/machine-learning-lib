"""Built-in scalar metrics operating on aligned series."""

import numpy as np

from .. import register


@register.metric("mae", input="value", direction="min")
def mean_absolute_error(actual, predicted, *, sample_weight=None) -> float:
    if not actual.index.equals(predicted.index) or actual.isna().any() or predicted.isna().any():
        raise ValueError("MAE requires complete, aligned targets and predictions")
    return float(np.average((actual - predicted).abs(), weights=sample_weight))


@register.metric("brier_score", input="probability", direction="min")
def brier_score(actual, predicted, *, positive_class=1, sample_weight=None) -> float:
    if not predicted.between(0, 1).all():
        raise ValueError("Brier score requires probabilities between zero and one")
    indicators = actual.eq(positive_class).astype(float)
    return float(np.average((indicators - predicted) ** 2, weights=sample_weight))

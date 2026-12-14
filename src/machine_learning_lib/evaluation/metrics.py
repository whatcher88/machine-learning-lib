"""Built-in scalar metrics operating on aligned series."""

from .. import register


@register.metric("mae", input="value", direction="min")
def mean_absolute_error(actual, predicted) -> float:
    if not actual.index.equals(predicted.index) or actual.isna().any() or predicted.isna().any():
        raise ValueError("MAE requires complete, aligned targets and predictions")
    return float((actual - predicted).abs().mean())

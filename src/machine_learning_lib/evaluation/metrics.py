"""Built-in scalar metrics operating on aligned series or a labeled class matrix."""

import numpy as np

from .. import register
from ._operating_point import SELECT, measure


class UndefinedMetric(ValueError):
    """Valid inputs with no defined score, for instance a slice with no positives."""


def _numeric(series):
    if series.dtype.kind not in "iuf" or series.isna().any() or not np.isfinite(series).all():
        raise ValueError("Expected finite numeric targets and predictions")
    return series.to_numpy(dtype=float)


def _regression(actual, predicted):
    if not actual.index.equals(predicted.index):
        raise ValueError("Regression requires aligned targets and predictions")
    # Promote before subtraction, even when both inputs contain unsigned integers.
    return _numeric(actual), _numeric(predicted)


@register.metric("mae", input="value", direction="min", unit="target")
def mean_absolute_error(actual, predicted, *, sample_weight=None) -> float:
    y, p = _regression(actual, predicted)
    return float(np.average(abs(y - p), weights=sample_weight))


@register.metric("mse", input="value", direction="min", unit="target_squared")
def mean_squared_error(actual, predicted, *, sample_weight=None) -> float:
    y, p = _regression(actual, predicted)
    return float(np.average((y - p) ** 2, weights=sample_weight))


@register.metric("rmse", input="value", direction="min", unit="target")
def root_mean_squared_error(actual, predicted, *, sample_weight=None) -> float:
    return mean_squared_error(actual, predicted, sample_weight=sample_weight) ** 0.5


@register.metric("mape", input="value", direction="min", unit="fraction")
def mean_absolute_percentage_error(actual, predicted, *, sample_weight=None) -> float:
    y, p = _regression(actual, predicted)
    if sample_weight is not None:
        keep = np.asarray(sample_weight) > 0
        y, p, sample_weight = y[keep], p[keep], np.asarray(sample_weight)[keep]
    if (y == 0).any():
        raise UndefinedMetric("zero target")
    return float(np.average(abs((y - p) / y), weights=sample_weight))


def _totals(actual, predicted):
    y, p = _regression(actual, predicted)
    if not len(y):
        raise UndefinedMetric("no rows")
    total = y.sum()
    if total == 0:
        raise UndefinedMetric("the answer adds up to zero")
    if total < 0:
        raise UndefinedMetric("the answer adds up to less than zero")
    return y, p, total


# No direction: the sign says which way the forecast leans, so neither end is better.
@register.metric("bias", input="value", unit="fraction")
def bias(actual, predicted) -> float:
    _, p, total = _totals(actual, predicted)
    return float(p.sum() / total - 1)


@register.metric("wape", input="value", direction="min", unit="fraction")
def wape(actual, predicted) -> float:
    y, p, total = _totals(actual, predicted)
    return float(abs(y - p).sum() / total)


@register.metric("r2", input="value", direction="max", unit="ratio")
def r2(actual, predicted, *, sample_weight=None) -> float:
    y, p = _regression(actual, predicted)
    active = y if sample_weight is None else y[np.asarray(sample_weight) > 0]
    if np.ptp(active) == 0:
        raise UndefinedMetric("constant target")
    mean = np.average(y, weights=sample_weight)
    variance = np.average((y - mean) ** 2, weights=sample_weight)
    return float(1 - np.average((y - p) ** 2, weights=sample_weight) / variance)


def _classes(actual, predicted):
    if not actual.index.equals(predicted.index) or len(predicted.columns) < 2:
        raise ValueError("Expected aligned probabilities with an explicit class axis")
    if not all(dtype.kind in "iuf" for dtype in predicted.dtypes):
        raise ValueError("Expected numeric class probabilities")
    p = predicted.to_numpy(dtype=float)
    if not ((p >= 0) & (p <= 1)).all() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Invalid class probabilities")
    # Never infer the class axis from a slice, or let a metric alphabetize its labels.
    y = predicted.columns.get_indexer(actual)
    if (y < 0).any():
        raise ValueError("Target outside the declared probability class axis")
    return y, p


@register.metric("accuracy", input="probabilities", direction="max", unit="fraction")
def accuracy(actual, predicted, *, sample_weight=None) -> float:
    y, p = _classes(actual, predicted)
    return float(np.average(y == p.argmax(axis=1), weights=sample_weight))


@register.metric("log_loss", input="probabilities", direction="min", unit="nats")
def log_loss(actual, predicted, *, sample_weight=None) -> float:
    y, p = _classes(actual, predicted)
    likelihood = p[np.arange(len(y)), y]
    losses = -np.log(np.maximum(likelihood, np.finfo(float).eps))
    return float(np.average(losses, weights=sample_weight))


@register.metric("multiclass_brier_score", input="probabilities", direction="min", unit="score")
def multiclass_brier_score(actual, predicted, *, sample_weight=None) -> float:
    y, p = _classes(actual, predicted)
    errors = p.copy()
    errors[np.arange(len(y)), y] -= 1
    return float(np.average((errors**2).sum(axis=1), weights=sample_weight))


@register.metric("macro_f1", input="probabilities", direction="max", unit="fraction")
def macro_f1(actual, predicted, *, sample_weight=None) -> float:
    y, p = _classes(actual, predicted)
    labels = p.argmax(axis=1)
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    total = np.bincount(y, weights, minlength=p.shape[1])
    total += np.bincount(labels, weights, minlength=p.shape[1])
    if (total == 0).any():
        raise UndefinedMetric("class absent from targets and predictions")
    hits = np.bincount(y, weights * (y == labels), minlength=p.shape[1])
    return float((2 * hits / total).mean())


def _binary(actual, predicted, positive_class):
    if (
        not actual.index.equals(predicted.index)
        or predicted.dtype.kind not in "iuf"
        or predicted.isna().any()
        or not predicted.between(0, 1).all()
    ):
        raise ValueError("Expected aligned probabilities between zero and one")
    if len(set(actual) | {positive_class}) > 2:
        raise ValueError("Expected binary targets including the declared positive class")
    return actual.eq(positive_class).to_numpy(dtype=bool), _numeric(predicted)


@register.metric("binary_log_loss", input="probability", direction="min", unit="nats")
def binary_log_loss(actual, predicted, *, positive_class=1, sample_weight=None) -> float:
    y, p = _binary(actual, predicted, positive_class)
    likelihood = np.where(y, p, 1 - p)
    losses = -np.log(np.maximum(likelihood, np.finfo(float).eps))
    return float(np.average(losses, weights=sample_weight))


@register.metric("brier_score", input="probability", direction="min", unit="score")
def brier_score(actual, predicted, *, positive_class=1, sample_weight=None) -> float:
    y, p = _binary(actual, predicted, positive_class)
    return float(np.average((y - p) ** 2, weights=sample_weight))


@register.metric("auc_pr", input="probability", direction="max", unit="fraction")
def auc_pr(actual, predicted, *, positive_class=1, sample_weight=None) -> float:
    """Average precision, summing precision times the increase in recall at each score."""
    from sklearn.metrics import average_precision_score

    y, p = _binary(actual, predicted, positive_class)
    if not np.average(y, weights=sample_weight):
        raise UndefinedMetric("no positives")
    return float(average_precision_score(y, p, sample_weight=sample_weight))


@register.metric("roc_auc", input="probability", direction="max", unit="fraction")
def roc_auc(actual, predicted, *, positive_class=1, sample_weight=None) -> float:
    from sklearn.metrics import roc_auc_score

    y, p = _binary(actual, predicted, positive_class)
    if not np.average(y, weights=sample_weight):
        raise UndefinedMetric("no positives")
    if not np.average(~y, weights=sample_weight):
        raise UndefinedMetric("no negatives")
    return float(roc_auc_score(y, p, sample_weight=sample_weight))


def operating_point(actual, predicted, *, positive_class=1, sample_weight=None, threshold=SELECT):
    y, p = _binary(actual, predicted, positive_class)
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    return measure(y, p, weights, threshold)


@register.metric("recall_at_1pct_fpr", input="probability", direction="max", unit="fraction")
def recall_at_1pct_fpr(actual, predicted, *, positive_class=1, sample_weight=None) -> float:
    point = operating_point(
        actual, predicted, positive_class=positive_class, sample_weight=sample_weight
    )
    if point["reason"]:
        raise UndefinedMetric(point["reason"])
    return point["recall"]

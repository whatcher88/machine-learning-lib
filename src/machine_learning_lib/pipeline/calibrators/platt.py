"""Platt sigmoid scaling on independent, unsampled positive-class scores."""

from collections import Counter
from typing import Annotated, Literal, Self

import numpy as np
from pandas import DataFrame, Series
from pydantic import Field

from machine_learning_lib import Calibrator, register

from .._routing import group_rows, routes


def _scores(scores: Series) -> np.ndarray:
    if (
        not scores.index.is_unique
        or scores.dtype.kind not in "iuf"
        or scores.isna().any()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite calibration scores with unique keys")
    return scores.to_numpy(dtype=float)


def _fit(scores, labels, min_positives=1, min_negatives=1):
    """Fit Platt's prior-smoothed targets, including for perfectly separated scores."""
    from scipy.optimize import minimize
    from scipy.special import expit

    positives = int(labels.sum())
    negatives = len(labels) - positives
    counts = {"positives": positives, "negatives": negatives}
    if positives < min_positives or negatives < min_negatives:
        return {**counts, "fallback": "sparse"}

    # Keep the optimizer well scaled even when the raw margins are very large.
    scale = float(np.max(np.abs(scores))) or 1.0
    x = scores / scale
    center = float(x.mean())
    x = x - center
    spread = float(np.max(np.abs(x))) or 1.0
    x = x / spread
    targets = np.where(labels, (positives + 1) / (positives + 2), 1 / (negatives + 2))

    def loss(params):
        logits = x * params[0] + params[1]
        residual = expit(logits) - targets
        value = np.mean(np.logaddexp(0, logits) - targets * logits)
        return value, np.array([(residual * x).mean(), residual.mean()])

    initial = [0.0, np.log((positives + 1) / (negatives + 1))]
    result = minimize(loss, initial, jac=True, method="L-BFGS-B", tol=1e-10)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Platt calibration did not converge: {result.message}")
    slope, intercept = result.x.tolist()
    return {
        **counts,
        "scale": scale,
        "center": center,
        "slope": slope / spread,
        "intercept": intercept,
    }


@register.calibrator("platt")
class Platt(Calibrator):
    """Fit one global sigmoid and optional supported per-dimension sigmoids."""

    accepts_probability = True

    def __init__(
        self,
        scope: Literal["global", "by_dimension"] = "global",
        dimension: str | None = None,
        min_positives: Annotated[int, Field(gt=0)] = 1,
        min_negatives: Annotated[int, Field(gt=0)] = 1,
        fallback: Literal["global"] = "global",
    ):
        if scope not in ("global", "by_dimension") or fallback != "global":
            raise ValueError("Expected global or by_dimension scope with global fallback")
        if (scope == "by_dimension") != (dimension is not None) or (
            dimension is not None and (not isinstance(dimension, str) or not dimension.strip())
        ):
            raise ValueError("Specify a dimension exactly for by_dimension calibration")
        if any(type(n) is not int or n < 1 for n in (min_positives, min_negatives)):
            raise ValueError("Expected positive calibration support limits")
        self.policy = {
            "scope": scope,
            "dimension": dimension,
            "min_positives": min_positives,
            "min_negatives": min_negatives,
            "fallback": fallback,
        }
        self.context_fields = (dimension,) if dimension else ()
        self.min_positives = min_positives
        self.min_negatives = min_negatives
        self.fallback_counts: dict[str, int] = {}

    def fit(self, scores: Series, y: Series, *, context: DataFrame | None = None) -> Self:
        if self.state is not None:
            raise RuntimeError("Expected a fresh calibrator")
        raw = _scores(scores)
        if not scores.index.equals(y.index) or y.isna().any() or set(y) != {0, 1}:
            raise ValueError("Platt calibration requires aligned labels with both classes")
        labels = y.to_numpy(dtype=int)
        groups = group_rows(scores.index, self.context_fields, context)
        self.state = {
            "policy": self.policy.copy(),
            "global": _fit(raw, labels),
            "missing_rows": len(groups.pop(None, ())),
            "groups": [
                {
                    "value": name,
                    **_fit(raw[rows], labels[rows], self.min_positives, self.min_negatives),
                }
                for name, rows in groups.items()
            ],
        }
        return self

    def restore(self, reader) -> None:
        super().restore(reader)
        if self.state.get("policy") != self.policy:
            raise ValueError("Calibration policy disagrees with fitted state")

    def transform(self, scores: Series, *, context: DataFrame | None = None) -> Series:
        if self.state is None:
            raise RuntimeError("Platt calibrator is not fitted")
        raw = _scores(scores)
        calibrated = np.empty_like(raw)
        counts = Counter()
        for rows, mapping in routes(scores.index, self.context_fields, context, self.state, counts):
            # Extreme finite scores can saturate the sigmoid. A constant calibration
            # sample has zero slope and needs no division by the fitted scale.
            logits = mapping["intercept"]
            if mapping["slope"]:
                with np.errstate(over="ignore"):
                    x = raw[rows] / mapping["scale"] - mapping["center"]
                    logits = mapping["slope"] * x + logits
            calibrated[rows] = np.exp(-np.logaddexp(0, -logits))
        self.fallback_counts = dict(counts)
        return Series(calibrated, index=scores.index, name="probability")

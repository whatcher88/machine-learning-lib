"""Aggregate scores across fits. Prediction rows are never averaged."""

from math import isfinite
from statistics import mean, stdev

import pandas as pd

from ..types import Headline, TrainerSpec


def summarize(
    scores: dict[int, dict[str, float]], *, planned: int, policy: TrainerSpec
) -> tuple[dict[str, float], dict]:
    """Require complete decision metrics and retain coverage for optional metrics."""
    if planned < 1 or set(scores) != set(range(planned)):
        raise ValueError(f"Expected all {planned} folds, got {sorted(scores)}")
    required = {policy.optimize, *policy.tie_break}
    keys = required.union(*(row.keys() for row in scores.values()))
    means, stats = {}, {}
    for key in sorted(keys):
        values = [
            float(row[key])
            for row in scores.values()
            if row.get(key) is not None and isfinite(row[key])
        ]
        if len(values) == planned:
            means[key] = mean(values)
        elif key in required:
            raise ValueError(f"Expected {planned} finite scores for {key}, got {len(values)}")
        stats[key] = {
            "std": stdev(values) if len(values) > 1 else None,
            "valid_folds": len(values),
        }
    return means, stats


def headline(
    policy: TrainerSpec, point: str, scores: dict, fits: int, std: float | None
) -> Headline:
    return Headline(
        metric=policy.optimize,
        value=scores[f"test/{policy.optimize}"],
        direction=policy.direction,
        best_point=point,
        aggregation="single" if fits == 1 else "mean",
        fits=fits,
        std=std,
    )


def summarize_segments(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Verify the shared segment population and keep operating points per fold.

    The segments of a leaderboard also have sums: the actual one is the same in every fold,
    and the predicted one is the mean of the folds.
    """
    identity = [
        "definition_digest",
        "dimension",
        "label",
        "is_missing",
        "is_reference",
        "covered_rows",
        "overlap_rows",
        "missing_rows",
        "population_rows",
        "rows",
        "share",
        "weight",
        "metric",
        "version",
        "direction",
        "unit",
        "split",
        "point_id",
    ]
    reference = frames[0][identity].reset_index(drop=True)
    for frame in frames[1:]:
        if not reference.equals(frame[identity].reset_index(drop=True)):
            raise ValueError("Segment membership or definitions changed between folds")
    sums = {"actual", "predicted"} <= set(frames[0])
    result = []
    for row, observations in zip(
        reference.to_dict("records"), zip(*(f.itertuples() for f in frames))
    ):
        values = [float(r.value) for r in observations if pd.notna(r.value) and isfinite(r.value)]
        reasons = sorted({r.reason for r in observations if pd.notna(r.reason)})
        result.append(
            {
                **row,
                "value": mean(values) if values else None,
                "std": stdev(values) if len(values) > 1 else None,
                "valid_folds": len(values),
                "status": "ok"
                if len(values) == len(frames)
                else "partial"
                if values
                else "undefined",
                "reason": ", ".join(reasons) or None,
            }
        )
        if sums:
            predicted = [r.predicted for r in observations]
            result[-1]["actual"] = observations[0].actual
            result[-1]["predicted"] = None if pd.isna(predicted).any() else mean(predicted)
    return pd.DataFrame(result)

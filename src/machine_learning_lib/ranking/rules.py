"""Read a finished ranking: which runs pass the checks, and which ones are a tie."""

from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, model_validator


class Range(BaseModel):
    """The values of one test metric that pass, with both ends included."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _check_ends(self):
        if self.min is None and self.max is None:
            raise ValueError("A check needs min, max or both")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("The min of a check is above its max")
        return self

    def allows(self, value: float | None) -> bool:
        return (
            value is not None
            and (self.min is None or value >= self.min)
            and (self.max is None or value <= self.max)
        )


def within_tie(value: float, best: float, tie_within: float | None) -> bool:
    """Say whether a value is tied with the best one. Without tie_within, only an equal one is."""
    return abs(value - best) <= (tie_within or 0) * abs(best)


def judge(
    spec, metric: str, ranked: list[dict], *, barred: list[bool] | None = None
) -> list[dict]:
    """Take the metrics of the ranked runs, best first, and say what the rules say of each.

    A tie is measured from the best run that passes every check, so a run that fails one is
    never part of it. Without checks or tie_within, that part of the answer is left out.
    barred has one true or false per run, and a barred run is left out as one that fails is.
    """
    failed = [
        [name for name, limits in spec.checks.items() if not limits.allows(row.get(f"test/{name}"))]
        for row in ranked
    ]
    barred = [False] * len(ranked) if barred is None else barred
    scores = [
        None if fails or out else row[f"test/{metric}"]
        for row, fails, out in zip(ranked, failed, barred, strict=True)
    ]
    best = next((score for score in scores if score is not None), None)
    close = [score is not None and within_tie(score, best, spec.tie_within) for score in scores]
    result = []
    for fails, near in zip(failed, close, strict=True):
        row = {"failed_checks": fails} if spec.checks else {}
        if spec.tie_within:
            row["tied_for_first"] = near and sum(close) > 1
        result.append(row)
    return result


def failed_segment_gates(gates, values: dict) -> list[dict]:
    """The gates of a segment that one entry does not pass, in the order of the gates.

    values has what the entry measured, by segment and metric. A value that is missing fails.
    """
    return [
        {
            "metric": gate.metric,
            "segment": gate.segment,
            "value": value,
            "min": gate.min,
            "max": gate.max,
        }
        for gate in gates
        if gate.segment is not None
        and not gate.allows(value := values.get((gate.segment, gate.metric)))
    ]


def measured(scores: dict, metric: str) -> bool:
    """Say whether the scores of an entry have the metric, on all rows or in a segment."""
    return any(metric in part["metrics"] for part in (scores["all"], *scores["segments"].values()))


def opened(scores: dict, metrics: Sequence[str], segments: Iterable[str]) -> dict:
    """The scores of one entry, with the segments and the metrics in the order given."""

    def ordered(part):
        found = part["metrics"]
        return {**part, "metrics": {name: found[name] for name in metrics if name in found}}

    return {
        "all": ordered(scores["all"]),
        "segments": {name: ordered(scores["segments"][name]) for name in segments},
    }


def by_segment(
    scores: Sequence[dict],
    metric: str,
    segments: Iterable[str],
    direction: str | None,
    tie_within: float | None,
) -> list[dict]:
    """One metric of each entry, best ranked first, on all rows and on each segment.

    Each column has its best and tied marks. Without a direction nothing is marked.
    """
    segments = list(segments)

    def cell(part):
        value = part["metrics"].get(metric)
        return {"value": value, "rows": part["rows"], "best": False, "tied": False}

    entries = [
        {
            "all": cell(found["all"]),
            "segments": {name: cell(found["segments"][name]) for name in segments},
        }
        for found in scores
    ]
    if direction:
        _mark([row["all"] for row in entries], direction, tie_within)
        for name in segments:
            _mark([row["segments"][name] for row in entries], direction, tie_within)
    return entries


def _mark(cells: list[dict], direction: str, tie_within: float | None) -> None:
    """Mark the best value of a column, and the others that are tied with it."""
    values = [cell["value"] for cell in cells if cell["value"] is not None]
    if not values:
        return
    best = min(values) if direction == "min" else max(values)
    first = next(cell for cell in cells if cell["value"] == best)
    first["best"] = True
    for cell in cells:
        value = cell["value"]
        near = value is not None and within_tie(value, best, tie_within)
        cell["tied"] = cell is not first and near

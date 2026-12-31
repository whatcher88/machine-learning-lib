"""Read a finished ranking: which runs pass the checks, and which ones are a tie."""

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
    gap = 0 if best is None else (spec.tie_within or 0) * abs(best)
    close = [score is not None and abs(score - best) <= gap for score in scores]
    result = []
    for fails, near in zip(failed, close, strict=True):
        row = {"failed_checks": fails} if spec.checks else {}
        if spec.tie_within:
            row["tied_for_first"] = near and sum(close) > 1
        result.append(row)
    return result

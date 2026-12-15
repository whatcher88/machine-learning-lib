"""Check selected-point evidence independently of any supplied comparison key."""

from collections.abc import Sequence
from math import isfinite
from numbers import Real

from ..results._tables import canonical
from ..tasks.aggregation import summarize
from ..types import TaskResult, TrainerSpec
from .policy import Reference

_SINGLE = {"train", "evaluate"}
_FOLDED = {
    "cross_validation",
    "tune",
    "feature_selection",
    "validation_curves",
    "learning_curves",
    "time_learning_curves",
}


def finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _folds_match(reference, result, planned, rows):
    table = result.tables.get("folds")
    if table is None or not table.columns.is_unique:
        return False
    if "selected" in table:
        if "point_id" not in table or not table.selected.equals(
            table.point_id == result.selected_point
        ):
            return False
        # Search retains validation rows for every candidate. Only the winner sees test.
        other = table.loc[~table.selected]
        test_fields = [k for k in table if k == "test_rows" or k.startswith("test/")]
        if other[test_fields].notna().any().any():
            return False
        table = table.loc[table.selected]
    records = table.to_dict("records")
    if len(records) != planned or any(
        type(r.get("fold")) is not int
        or r.get("point_id") != result.selected_point
        or r.get("test_rows") != rows
        for r in records
    ):
        return False
    (primary, direction), *ties = reference.decisions
    policy = TrainerSpec(
        seed=0, optimize=primary, direction=direction, tie_break=tuple(name for name, _ in ties)
    )
    for split in ("validation", "test"):
        scores = {}
        for row in records:
            values = {name: row.get(f"{split}/{name}") for name, _ in reference.decisions}
            if not all(finite(v) for v in values.values()):
                return False
            scores[row["fold"]] = values
        try:
            means, stats = summarize(scores, planned=planned, policy=policy)
        except ValueError:
            return False
        for name, value in means.items():
            reported = result.metrics.get(f"{split}/{name}")
            if not finite(reported) or reported != value:
                return False
        if split == "test" and result.headline.std != stats[primary]["std"]:
            return False
    return True


def _predictions_match(frame, keys, planned):
    # Prediction persistence is optional. When present it supplies an independent
    # check on order, dropped rows and repeated or missing fold assignments.
    if frame is None:
        return True
    if len(frame) != planned * len(keys):
        return False
    if planned == 1:
        return canonical(frame.index.tolist()) == canonical(keys)
    if frame.index.names[0] != "fold" or frame.index.nlevels < 2:
        return False
    if set(frame.index.get_level_values(0)) != set(range(planned)):
        return False
    return all(
        canonical(frame.xs(i, level=0).index.tolist()) == canonical(keys) for i in range(planned)
    )


def exclusion(
    reference: Reference,
    plan: dict,
    result: TaskResult,
    *,
    scoring_fingerprints: Sequence[str],
) -> str | None:
    """Return None only for a complete, comparable result from a trusted worker."""
    if not reference.enabled_for(plan):
        return "opted_out"
    task = plan["task"]
    if task == "adversarial_validation" or plan.get("source_run_id"):
        return "diagnostic"
    if task not in _SINGLE | _FOLDED or result.schema_version != 1:
        return "incompatible"
    headline = result.headline
    if not headline or not result.selected_point:
        return "incomplete"
    if not plan.get("fingerprints", {}).get("scoring"):
        return "unverified"
    if (
        not reference.matches(plan)
        or (headline.metric, headline.direction) != reference.decisions[0]
    ):
        return "incompatible"
    if headline.comparability_key not in (None, reference.comparability_key):
        return "disputed"
    if not finite(headline.value) or headline.best_point != result.selected_point:
        return "incomplete"
    for name, _ in reference.decisions:
        if not finite(result.metrics.get(f"test/{name}")):
            return "incomplete"
    if headline.value != result.metrics[f"test/{headline.metric}"]:
        return "disputed"
    keys = plan.get("scored_keys", plan["partitions"]["partitions"]["test"])
    if task in _SINGLE:
        planned = 1
        if (
            headline.aggregation != "single"
            or headline.std is not None
            or result.selected_point != task
            or result.diagnostics.get("counts", {}).get("rows") != len(keys)
        ):
            return "incomplete"
    else:
        planned = plan["options"]["parameters"].get("folds")
        if (
            type(planned) is not int
            or planned < 2
            or len(plan["partitions"].get("folds", ())) != planned
            or headline.aggregation != "mean"
            or not finite(headline.std)
            or (task == "cross_validation" and result.selected_point != "all_folds")
            or not _folds_match(reference, result, planned, len(keys))
        ):
            return "incomplete"
    if type(headline.fits) is not int or headline.fits != planned:
        return "incomplete"
    if not _predictions_match(result.tables.get("predictions"), keys, planned):
        return "incomplete"
    if not scoring_fingerprints or len(scoring_fingerprints) != planned:
        return "unverified"
    if any(value != reference.scoring for value in scoring_fingerprints):
        return "incompatible"
    return None

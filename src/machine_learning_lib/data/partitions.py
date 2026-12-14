"""Forward, day-granularity partitions for a single training task."""

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd


@dataclass(frozen=True)
class PartitionManifest:
    """Ordered source keys for every assignment and exclusion, before fitting."""

    partitions: dict[str, tuple]
    excluded: tuple
    excluded_counts: dict[str, int]
    filtered: tuple
    outside: tuple
    expressions: dict[str, str]


def plan_partitions(
    flags: pd.DataFrame,
    *,
    validation_start: date,
    test_start: date | None,
    horizon_days: int,
    gap_days: int,
    correction_days: int,
    calibration_days: int,
    inner_validation_days: int,
    outcomes_through: date | None,
    expressions: dict[str, str],
) -> PartitionManifest:
    """Reserve windows backwards. Each earlier forecast ends before the next start."""
    windows = {
        "correction": correction_days,
        "calibration": calibration_days,
        "inner_validation": inner_validation_days,
    }
    for field, count in {"horizon": horizon_days, "gap": gap_days, **windows}.items():
        if type(count) is not int or count < 0:
            raise ValueError(f"{field}_days must be a nonnegative integer")

    days = flags.day
    eligible = flags.eligible
    pool = eligible & flags.pool
    test = eligible & flags.test
    if (pool & test).any():
        raise ValueError("train_period and test_period overlap")
    if not test.any():
        raise ValueError("Empty test partition")
    # Preassigned periods may have no date literal. Preserve the cutoff even
    # when a dataset filter removes the first assigned test day.
    test_start = test_start or days[flags.test].min()
    if validation_start >= test_start or (days[pool] >= test_start).any():
        raise ValueError(f"Training pool must precede test start {test_start}")
    required = days[test].max() + timedelta(days=horizon_days)
    if outcomes_through is not None and required > outcomes_through:
        raise ValueError(f"Test labels require outcomes through {required}")

    def keys(mask: pd.Series) -> tuple:
        return tuple(days.index[mask])

    gap = timedelta(days=max(gap_days, horizon_days))
    partitions = {"test": keys(test)}
    counts = {}
    excluded = pd.Series(False, index=days.index)
    starts: dict[str, date | None] = {"validation": validation_start}
    start = validation_start
    for role, length in windows.items():
        if length:
            start = start - gap - timedelta(days=length)
            starts[role] = start
    starts["train"] = None

    boundary = test_start
    for role, start in starts.items():
        stop = boundary - gap
        candidates = pool & (days < boundary)
        if start is not None:
            candidates &= days >= start
        kept = candidates & (days < stop)
        if not kept.any():
            raise ValueError(
                f"Insufficient history for {role}: need rows "
                f"from {start or 'snapshot start'} before {stop}"
            )
        partitions[role] = keys(kept)
        counts[role] = int((candidates & ~kept).sum())
        excluded |= candidates & ~kept
        if start is not None:
            boundary = start

    return PartitionManifest(
        partitions=dict(reversed(partitions.items())),
        excluded=keys(excluded), excluded_counts=dict(reversed(counts.items())),
        filtered=keys(~eligible), outside=keys(eligible & ~pool & ~test),
        expressions=expressions,
    )

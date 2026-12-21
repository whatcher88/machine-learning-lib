"""Plan deterministic validation, held-out fitting stages and frozen row assignments."""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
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
    split_method: str = "time_based"
    split_seed: int | None = None
    groups: dict[str, tuple] = field(default_factory=dict)
    windows: dict[str, dict[str, str]] = field(default_factory=dict)


def _canonical(value) -> str:
    # A persisted manifest uses ISO dates and JSON arrays for composite keys.
    return json.dumps(value, sort_keys=True, default=str, allow_nan=False)


def _validation(
    flags: pd.DataFrame,
    candidates: pd.Series,
    method: str,
    validation_size: float | None,
    seed: int | None,
    stratify: bool,
    replay: Mapping | None,
) -> pd.Series:
    """Select only from eligible rows. Input order is canonical before seeding."""
    if "fold_validation" in flags:
        return flags.fold_validation & candidates
    if method in ("source", "preassigned"):
        if "validation" not in flags:
            raise ValueError("Preassigned split requires validation_condition")
        return flags.validation & candidates
    if method not in {"random", "stratified", "grouped"}:
        raise ValueError(f"Unknown split_method: {method}")
    if validation_size is None or not 0 < validation_size < 1:
        raise ValueError(
            f"split_method {method} requires validation_size between zero and one"
        )
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Split seed must be an unsigned 32-bit integer")

    rows = flags.loc[candidates]
    if method == "grouped":
        if "group" not in rows or rows.group.isna().any():
            raise ValueError("Grouped split requires a non-null group_column")
        if stratify:
            raise ValueError("Grouped holdouts cannot also stratify")
    if replay is not None and "validation" in replay["partitions"]:
        keys = {_canonical(key) for key in replay["partitions"]["validation"]}
        return candidates & pd.Series(
            [_canonical(key) in keys for key in flags.index], index=flags.index
        )

    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    if method == "grouped":
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=validation_size, random_state=seed
        )
        _, selected = next(splitter.split(rows, groups=rows.group))
    else:
        labels = rows.target if stratify or method == "stratified" else None
        if labels is not None and labels.isna().any():
            raise ValueError("Cannot stratify on missing labels")
        _, selected = train_test_split(
            range(len(rows)),
            test_size=validation_size,
            random_state=seed,
            stratify=labels,
        )
    return candidates & flags.index.isin(rows.index[selected])


def plan_partitions(
    flags: pd.DataFrame,
    *,
    validation_start: date | None,
    test_start: date | None,
    horizon_days: int,
    gap_days: int,
    correction_days: int,
    calibration_days: int,
    inner_validation_days: int,
    outcomes_through: date | None,
    expressions: dict[str, str],
    split_method: str = "time_based",
    validation_size: float | None = None,
    split_seed: int = 0,
    stratify: bool = False,
    replay: PartitionManifest | Mapping | None = None,
    selected: frozenset[str] | None = None,
    has_test: bool = True,
    before_folds: bool = False,
) -> PartitionManifest:
    """Reserve windows backwards and check outcome maturity at every boundary."""
    windows = {
        "correction": correction_days,
        "calibration": calibration_days,
        "inner_validation": inner_validation_days,
    }
    for name, count in {"horizon": horizon_days, "gap": gap_days, **windows}.items():
        if type(count) is not int or count < 0:
            raise ValueError(f"{name}_days must be a nonnegative integer")

    if isinstance(replay, PartitionManifest):
        replay = asdict(replay)
    available = {"train"}
    if has_test:
        available.add("test")
    if split_method != "none":
        available.add("validation")
    if selected and selected - available:
        missing = ", ".join(sorted(selected - available))
        raise ValueError(f"No {missing} partition defined")
    requested = selected or available
    if replay is not None and (
        not isinstance(replay, Mapping)
        or not isinstance(replay.get("partitions"), Mapping)
        or not requested.issubset(replay["partitions"])
    ):
        raise ValueError("Incomplete frozen partition manifest")

    eligible = flags.eligible
    development = eligible & flags.train
    test = eligible & flags.test
    if split_method == "source":
        development = development | (eligible & flags.validation)
    if (development & test).any():
        raise ValueError("dataset.source.train and dataset.source.test overlap")
    if "test" in requested and not test.any():
        raise ValueError("Empty test partition")
    if requested != {"test"} and not development.any():
        raise ValueError("No eligible training rows")

    def keys(mask: pd.Series) -> tuple:
        return tuple(flags.index[mask])

    days = flags.get("day")
    observed = flags.get("available")
    if "test" in requested and observed is not None and observed[test].isna().any():
        raise ValueError("Missing outcome availability for test rows")
    forward = split_method == "time_based" and requested != {"test"}
    timed = forward and not before_folds
    if forward and (days is None or (timed and validation_start is None)):
        raise ValueError("Time split requires time_col and validation_start")
    if days is None and (any(windows.values()) or horizon_days or gap_days):
        raise ValueError("Day-based fit windows, horizon and gap require time_col")
    if days is not None:
        # Preserve the boundary even if a dataset filter removes the first test day.
        if test_start is None and flags.test.any():
            test_start = days[flags.test].min()
        embargo = gap_days or horizon_days or observed is not None
        if has_test and test_start is None and embargo:
            raise ValueError(
                "A test start date is required for validation label maturity"
            )
        if (
            test_start is not None
            and (forward or any(windows.values()) or embargo)
            and (
                (days[development] >= test_start).any()
                or (timed and validation_start >= test_start)
            )
        ):
            raise ValueError(f"Training rows must precede test start {test_start}")
        if "test" in requested:
            required = days[test].max() + timedelta(days=horizon_days)
            if observed is not None:
                required = max(required, observed[test].max())
            if outcomes_through is not None and required > outcomes_through:
                raise ValueError(f"Test labels require outcomes through {required}")
    elif observed is not None and (
        outcomes_through is None
        or ("test" in requested and observed[test].max() > outcomes_through)
    ):
        raise ValueError("Supply outcomes_through covering test availability")

    gap = timedelta(days=max(gap_days, horizon_days))

    def mature(mask, boundary):
        if boundary is not None:
            mask = mask & (days < boundary - gap)
        if observed is not None:
            mask = mask & observed.notna()
            if boundary is not None:
                mask &= observed < boundary
            elif outcomes_through is not None:
                mask &= observed <= outcomes_through
        return mask

    partitions = {"test": keys(test)} if "test" in requested else {}
    excluded = pd.Series(False, index=flags.index)
    counts = {}

    def assign(role, candidates, boundary):
        nonlocal excluded
        kept = mature(candidates, boundary)
        if not kept.any():
            raise ValueError(
                f"Insufficient history for {role}: need eligible rows before {boundary}"
            )
        partitions[role] = keys(kept)
        counts[role] = int((candidates & ~kept).sum())
        excluded |= candidates & ~kept
        return kept

    seed = None
    groups = {}

    def finish():
        if selected is not None:
            for role in partitions.keys() - selected:
                del partitions[role]
                groups.pop(role, None)
        ranges = {}
        if days is not None:
            for role, assigned in partitions.items():
                chosen = days.loc[days.index.isin(assigned)]
                if not chosen.empty:
                    ranges[role] = {
                        "first": str(chosen.min()),
                        "last": str(chosen.max()),
                    }
        result = PartitionManifest(
            partitions=dict(reversed(partitions.items())),
            excluded=keys(excluded),
            excluded_counts=dict(reversed(counts.items())),
            filtered=keys(~eligible),
            outside=keys(eligible & ~development & ~test),
            expressions=expressions,
            split_method=split_method,
            split_seed=seed,
            groups=groups,
            windows=ranges,
        )
        if replay is not None:
            expected, actual = replay, asdict(result)
            if "pool" in replay.get("excluded_counts", {}) and "before_split" in counts:
                # Older manifests used this key for exclusions before validation.
                recorded = actual["excluded_counts"]
                recorded["pool"] = recorded.pop("before_split")
            if "windows" not in replay:
                # Older manifests retained the keys without the derived date ranges.
                actual.pop("windows")
            if selected is not None:
                # A partial read only verifies the requested assignments.
                expected = {k: replay["partitions"][k] for k in selected}
                actual = result.partitions
            if _canonical(actual) != _canonical(expected):
                raise ValueError(
                    "Cannot replay frozen assignments: keys, groups or selection rules changed"
                )
        return result

    if requested == {"test"}:
        return finish()
    cutoff = (
        test_start
        if (forward or gap.days or observed is not None or any(windows.values()))
        else None
    )
    if before_folds:
        # CV draws validation folds from rows with mature labels before reserving fit windows.
        assign("train", development, cutoff)
        return finish()
    if split_method == "none":
        fit = development
        boundary = cutoff
    elif timed:
        validation = development & (days >= validation_start)
        fit = development & ~validation
        boundary = validation_start
        if "validation" in requested:
            assign("validation", validation, test_start)
    else:
        # A random assignment imposes no time order on validation. Honor a
        # chronological test boundary separately when label maturity requires it.
        usable = mature(development, cutoff)
        excluded |= development & ~usable
        if split_method not in ("source", "preassigned"):
            seed = replay.get("split_seed") if replay is not None else split_seed
        validation = _validation(
            flags, usable, split_method, validation_size, seed, stratify, replay
        )
        fit = usable & ~validation
        boundary = cutoff
        if (
            split_method in ("source", "preassigned")
            and days is not None
            and validation.any()
        ):
            candidates = flags.validation
            if split_method == "preassigned":
                candidates = candidates & flags.train
            start = days[candidates].min()
            if (days[fit] < start).all():
                # A forward preassignment is subject to the same embargo.
                boundary = start
        if "validation" in requested:
            assign("validation", validation, cutoff)
        if split_method == "grouped":
            for role, mask in (("train", fit), ("validation", validation)):
                groups[role] = tuple(flags.group[mask].unique().tolist())
            if set(groups["train"]) & set(groups["validation"]):
                raise ValueError("A group spans both frozen partitions")
        counts["before_split"] = int((development & ~usable).sum())

    if "train" not in requested:
        groups.pop("train", None)
        return finish()
    if boundary is None and any(windows.values()):
        if not fit.any():
            raise ValueError("Insufficient history for fit windows")
        boundary = days[fit].max() + timedelta(days=1)
    for role, length in windows.items():
        if length:
            start = boundary - gap - timedelta(days=length)
            candidates = fit & (days >= start)
            assign(role, candidates, boundary)
            fit &= ~candidates
            boundary = start
    assign("train", fit, boundary)
    return finish()

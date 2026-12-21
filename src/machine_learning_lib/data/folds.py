"""Freeze the validation folds and one shared test population before any fit."""

from dataclasses import dataclass, replace

import pandas as pd

from .partitions import PartitionManifest, plan_partitions


@dataclass(frozen=True)
class FoldManifest:
    partitions: dict[str, tuple]
    folds: tuple[PartitionManifest, ...]
    splitter: str


def _forward(flags, usable, count):
    from sklearn.model_selection import TimeSeriesSplit

    days = sorted(flags.day[usable].unique())
    if len(days) <= count:
        raise ValueError(f"Insufficient history for {count} forward folds")
    for _, validation in TimeSeriesSplit(n_splits=count).split(days):
        # Keep all rows of a day together. Include the final embargo in the audit.
        train = flags.train
        if validation[-1] != len(days) - 1:
            train = train & (flags.day <= days[validation[-1]])
        yield flags.assign(train=train), days[validation[0]]


def _non_temporal(flags, usable, count, splitter, seed):
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    rows = flags.loc[usable]
    if splitter == "grouped":
        if "group" not in rows or rows.group.isna().any():
            raise ValueError("Grouped folds require a non-null group_column")
        splits = GroupKFold(count).split(rows, groups=rows.group)
    elif splitter == "stratified":
        if "target" not in rows or rows.target.isna().any():
            raise ValueError("Stratified folds require class labels")
        if (rows.target.value_counts() < count).any():
            raise ValueError("Each class must have at least one row per fold")
        splits = StratifiedKFold(count, shuffle=True, random_state=seed).split(
            rows, rows.target
        )
    elif splitter == "random":
        splits = KFold(count, shuffle=True, random_state=seed).split(rows)
    else:
        raise ValueError(f"Unknown fold splitter {splitter!r}")
    for _, validation in splits:
        yield (
            flags.assign(fold_validation=flags.index.isin(rows.index[validation])),
            None,
        )


def plan_folds(
    flags: pd.DataFrame, *, folds: int, splitter: str, split_seed: int, **policy
) -> FoldManifest:
    """Use all eligible training rows, independent of the single-fit holdout."""
    if type(folds) is not int or folds < 2:
        raise ValueError("Cross-validation requires at least two folds")
    forward = splitter == "forward_time"
    method = "time_based" if forward else splitter
    shared = plan_partitions(
        flags, split_method=method, validation_start=None, before_folds=True, **policy
    )
    usable = flags.index.isin(shared.partitions["train"])
    assignments = (
        _forward(flags, usable, folds)
        if forward
        else _non_temporal(flags, usable, folds, splitter, split_seed)
    )
    plans = []
    for number, (assigned, boundary) in enumerate(assignments):
        try:
            fold = plan_partitions(
                assigned,
                validation_start=boundary,
                split_method=method,
                split_seed=split_seed,
                **policy,
            )
        except ValueError as exc:
            raise ValueError(f"Fold {number}: {exc}") from exc
        parts = dict(fold.partitions)
        if parts.pop("test", None) != shared.partitions.get("test"):
            raise ValueError("Test keys changed between folds")
        plans.append(
            replace(
                fold,
                partitions=parts,
                split_method=splitter,
                split_seed=split_seed if splitter in ("random", "stratified") else None,
            )
        )
    test = {k: v for k, v in shared.partitions.items() if k == "test"}
    return FoldManifest(test, tuple(plans), splitter)

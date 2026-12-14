"""CV owns its splits and retains stable, auditable row identities."""

from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib.data import load_dataset


def test_forward_ignores_single_holdout_and_applies_gap_once(example_request):
    spec = replace(example_request.dataset, validation_start="2026-01-02")
    cv = {"folds": 2, "splitter": "forward_time", "gap_days": 1}
    dataset = load_dataset(spec, cv=cv, gap_days=1)
    assert dataset.manifest.partitions == {"test": ("r11", "r12", "r13", "r14")}
    first, last = dataset.manifest.folds
    assert first.partitions == {"train": ("r01", "r02"), "validation": ("r04", "r05", "r06")}
    assert first.excluded == ("r03",)
    assert last.partitions["validation"] == ("r07", "r08", "r09")
    assert last.excluded == ("r06", "r10")
    assert all("test" not in f.partitions for f in dataset.manifest.folds)
    with pytest.raises(ValueError, match="Fold 0.*Insufficient history"):
        load_dataset(spec, cv=cv, calibration_days=2)
    with pytest.raises(ValueError, match="overlap"):
        load_dataset(replace(spec, train_period="units >= 0"), cv=cv)


def test_forward_reserves_each_inner_window_and_honors_late_outcomes(example_request):
    spec = example_request.dataset
    frame = pd.DataFrame(
        {
            "id": range(65),
            "day": pd.date_range("2026-01-01", periods=65).date,
            "units": [i % 2 for i in range(65)],
            "price": 1.0,
            "visits": 3,
        }
    )
    frame["available"] = frame.day
    frame.loc[1, "available"] = frame.day.iloc[18]
    frame.to_parquet(spec.uri)
    spec = replace(
        spec,
        availability_column="available",
        train_period="day < '2026-03-03'",
        test_period="day >= '2026-03-03'",
    )
    data = load_dataset(
        spec,
        cv={"folds": 2, "splitter": "forward_time"},
        calibration_days=2,
        correction_days=2,
        inner_validation_days=2,
    )
    for i, fold in enumerate(data.folds):
        start = (i + 1) * 20
        assert fold.validation.keys.tolist() == list(range(start, start + 20))
        assert fold.correction.keys.tolist() == [start - 3, start - 2]
        assert fold.calibration.keys.tolist() == [start - 6, start - 5]
        assert fold.stopping.keys.tolist() == [start - 9, start - 8]
        assert fold.train.keys.max() == start - 11
        assert (1 in fold.train.keys) == (i == 1)


@pytest.mark.parametrize("splitter", ["random", "stratified", "grouped"])
def test_non_temporal_folds_cover_full_pool_once_and_preserve_keys(example_request, splitter):
    spec = replace(
        example_request.dataset,
        horizon_days=0,
        split_seed=42,
        key=("id", "day"),
        group_column="store",
        time_col=None,
    )
    frame = pd.read_parquet(spec.uri)
    frame["store"] = frame.index // 2
    frame.to_parquet(spec.uri)
    cv = {"splitter": splitter, "folds": 2}
    data = load_dataset(spec, cv=cv)
    frame.iloc[::-1].to_parquet(spec.uri)
    replayed = load_dataset(spec, cv=cv)
    assert replayed.manifest == data.manifest
    pool = set(frame.set_index(list(spec.key)).index[:10])
    seen = set()
    for fold in data.folds:
        assert set(fold.train.keys).isdisjoint(fold.validation.keys)
        assert set(fold.train.keys).union(fold.validation.keys) == pool
        assert seen.isdisjoint(fold.validation.keys)
        seen.update(fold.validation.keys)
        if splitter == "stratified":
            assert set(fold.validation.y) == {0, 1}
        if splitter == "grouped":
            groups = frame.set_index(list(spec.key)).store
            assert set(groups.loc[fold.train.keys]).isdisjoint(groups.loc[fold.validation.keys])
    assert seen == pool
    assert seen.isdisjoint(data.test.keys)

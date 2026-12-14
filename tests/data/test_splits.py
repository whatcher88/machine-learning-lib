"""Keyed, deterministic validation and strict label-availability checks."""

import json
from dataclasses import asdict, replace
from datetime import date, timedelta

import pandas as pd
import pytest

from machine_learning_lib.data import load_dataset


@pytest.fixture
def spec(example_request):
    return replace(example_request.dataset, source="frame", horizon_days=0)


@pytest.fixture
def rows(spec):
    frame = pd.read_parquet(spec.uri)
    frame["account"] = [i // 2 for i in range(len(frame))]
    frame["assignment"] = ["train"] * 6 + ["validation"] * 4 + ["test"] * 4
    return frame


@pytest.mark.parametrize("method", ["random", "stratified", "grouped", "preassigned"])
def test_reproducible_holdout_and_frozen_replay(spec, rows, method):
    rule = "assignment == 'validation'" if method == "preassigned" else None
    grouped = method == "grouped"
    spec = replace(
        spec,
        split_method=method,
        validation_start=None,
        time_col=None,
        validation_size=0.4,
        validation_condition=rule,
        group_column="account" if grouped else None,
        split_seed=21,
    )
    first = load_dataset(spec, frame=rows)
    repeated = load_dataset(spec, frame=rows.sample(frac=1.0, random_state=4))
    assert first.manifest == repeated.manifest
    assert first.membership_digest == repeated.membership_digest
    train, validation = first.batches["train"], first.batches["validation"]
    assert len(train.X) == 6 and len(validation.X) == 4
    assert train.keys.intersection(validation.keys).empty
    assert first.manifest.partitions["test"] == ("r11", "r12", "r13", "r14")
    if method == "stratified":
        assert validation.y.sum() == 2
        equivalent = load_dataset(replace(spec, split_method="random", stratify=True), frame=rows)
        assert first.membership_digest == equivalent.membership_digest
    elif grouped:
        assert set(first.manifest.groups["validation"]).isdisjoint(first.manifest.groups["train"])
        assert len(first.manifest.groups["validation"]) == 2
    elif method == "preassigned":
        assert validation.keys.tolist() == ["r07", "r08", "r09", "r10"]
    if method != "preassigned":
        assert first.manifest.split_seed == 21
    frozen = json.loads(json.dumps(asdict(first.manifest)))
    replay = load_dataset(replace(spec, split_seed=123), frame=rows, replay=frozen)
    assert replay.manifest == first.manifest
    frozen["partitions"]["train"].append("r11")
    with pytest.raises(ValueError, match="replay|frozen"):
        load_dataset(spec, frame=rows, replay=frozen)


def test_replay_composite_dates_checks_eligibility(spec, rows):
    spec = replace(spec, key=("day", "id"))
    data = load_dataset(spec, frame=rows)
    saved = json.loads(json.dumps(asdict(data.manifest), default=str))
    replay = load_dataset(spec, frame=rows.iloc[::-1], replay=saved)
    assert replay.manifest == data.manifest
    with pytest.raises(ValueError, match="replay|frozen"):
        load_dataset(spec, frame=rows.iloc[1:], replay=saved)


def test_varying_availability_applies_at_each_boundary(spec, rows):
    rows["observed"] = rows["day"] + timedelta(days=1)
    rows.loc[1, "observed"] = date(2026, 1, 4)
    rows.loc[7, "observed"] = date(2026, 1, 11)
    spec = replace(spec, availability_column="observed")
    data = load_dataset(spec, frame=rows, calibration_days=3)
    assert data.manifest.partitions["train"] == ("r01",)
    assert data.manifest.partitions["calibration"] == ("r04", "r05")
    assert data.manifest.partitions["validation"] == ("r07", "r09")
    assert data.manifest.excluded == ("r02", "r03", "r06", "r08", "r10")
    with pytest.raises(ValueError, match="2026-01-15"):
        load_dataset(spec, frame=rows, outcomes_through=date(2026, 1, 14))
    rows.loc[12, "observed"] = None
    with pytest.raises(ValueError, match="availability"):
        load_dataset(spec, frame=rows)


@pytest.mark.parametrize(
    "method, parameters, pattern",
    [
        ("preassigned", {}, "validation_condition"),
        ("preassigned", {"validation_condition": "visits < 0"}, "validation"),
        ("grouped", {"validation_size": 0.1}, "group_column"),
        ("random", {"validation_size": 1}, "validation_size"),
        ("random", {"validation_size": 0.2, "split_seed": -1}, "seed"),
    ],
)
def test_invalid_split_policy(spec, rows, method, parameters, pattern):
    with pytest.raises(ValueError, match=pattern):
        load_dataset(replace(spec, split_method=method, **parameters), frame=rows)


def test_preassigned_keeps_unfiltered_validation_boundary(spec, rows):
    spec = replace(
        spec,
        split_method="preassigned",
        validation_condition="assignment == 'validation'",
        filters=("id != 'r07'",),
        horizon_days=1,
    )
    dataset = load_dataset(spec, frame=rows)
    assert dataset.manifest.excluded == ("r06", "r10")
    assert dataset.scoring_data("validation").keys.tolist() == ["r08", "r09"]


@pytest.mark.parametrize("role", ["test", "validation"])
def test_frozen_scoring_without_fit_rows_or_fit_weights(spec, rows, role):
    spec = replace(
        spec,
        key=("day", "id"),
        horizon_days=1,
        weight_column="fit_weight",
        scoring_weight_column="visits",
        features=("price",),
    )
    full = load_dataset(spec, frame=rows.assign(fit_weight=1.0))
    expected = full.scoring_data(role)
    partial = rows.loc[rows.id.isin(expected.keys.get_level_values("id"))]
    actual = load_dataset(spec, frame=partial, score_only=role)
    assert set(actual.batches) == {role}
    assert actual.manifest.partitions == {role: tuple(expected.keys)}
    pd.testing.assert_frame_equal(actual.scoring_data(role).X, expected.X)
    pd.testing.assert_series_equal(actual.scoring_data(role).y, expected.y)
    pd.testing.assert_series_equal(actual.scoring_data(role).sample_weight, expected.sample_weight)
    with pytest.raises(ValueError, match="scoring-only"):
        actual.training_data()
    with pytest.raises(ValueError, match="not loaded"):
        actual.scoring_data("validation" if role == "test" else "test")
    with pytest.raises(ValueError, match="score_only"):
        load_dataset(spec, frame=partial, score_only="train")
    with pytest.raises(ValueError, match="replay"):
        load_dataset(spec, frame=partial.iloc[1:], score_only=role, replay=full.manifest)


@pytest.mark.parametrize("method", ["preassigned", "stratified", "grouped", "random"])
def test_non_temporal_validation_scoring_replays_frozen_membership(spec, rows, method):
    spec = replace(
        spec,
        split_method=method,
        validation_start=None,
        time_col=None,
        validation_size=0.4,
        group_column="account" if method == "grouped" else None,
        validation_condition="assignment == 'validation'" if method == "preassigned" else None,
    )
    full = load_dataset(spec, frame=rows)
    expected = full.scoring_data("validation")
    selected = rows.loc[rows.id.isin(expected.keys)]
    for frame, replay in ((rows, None), (selected, full.manifest)):
        scored = load_dataset(spec, frame=frame, score_only="validation", replay=replay)
        assert set(scored.batches) == {"validation"}
        pd.testing.assert_frame_equal(scored.scoring_data("validation").X, expected.X)
    test = rows.loc[rows.id.isin(full.scoring_data("test").keys)].drop(
        columns=["account", "assignment"]
    )
    scored = load_dataset(spec, frame=test, score_only="test", replay=full.manifest)
    pd.testing.assert_frame_equal(scored.scoring_data("test").X, full.scoring_data("test").X)

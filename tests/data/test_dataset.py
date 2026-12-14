from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from machine_learning_lib.data import load_dataset
from machine_learning_lib.types import Batch, TrainingData


@pytest.fixture
def spec(example_request):
    return example_request.dataset


def write_rows(spec, rows):
    rows.to_parquet(spec.uri, index=False)


def test_read_raw_target_outside_context(spec):
    rows = pd.read_parquet(spec.uri)
    rows["units"] = rows["units"] / 2.0
    write_rows(spec, rows)
    dataset = load_dataset(replace(spec, label_condition=None, label_column="units", context=()))
    assert dataset.manifest.expressions["label_column"] == "units"
    test = dataset.scoring_data("test")
    assert test.context is None
    assert test.y.tolist() == [0.0, 0.5, 1.5, 0.5]


@pytest.mark.parametrize(("column", "message"), [
    ("missing", "Unknown"), ("visits", "outcome"), ("id", "outcome"), ("day", "numeric"),
])
def test_invalid_raw_target(spec, column, message):
    with pytest.raises(ValueError, match=message):
        load_dataset(replace(spec, label_condition=None, label_column=column))


def test_fixture_matches_shared_batches(spec, example_expected, example_batches):
    dataset = load_dataset(spec)
    training = dataset.training_data()
    assert isinstance(training, TrainingData)
    assert training.calibration is training.correction is None
    assert training.validation is dataset.scoring_data("validation")
    assert tuple(dataset.manifest.excluded) == tuple(example_expected["excluded"])
    assert dataset.manifest.excluded_counts == {"train": 1, "validation": 1}
    assert not dataset.manifest.filtered
    assert not dataset.manifest.outside
    assert dataset.manifest.expressions["label_condition"] == "units > 0"
    for role, keys in example_expected["partitions"].items():
        batch = training.train if role == "train" else dataset.scoring_data(role)
        assert isinstance(batch, Batch)
        assert dataset.manifest.partitions[role] == tuple(keys)
        assert batch.keys.tolist() == keys
        expected = example_batches[role]
        pd.testing.assert_frame_equal(batch.X, expected.X)
        pd.testing.assert_series_equal(batch.y, expected.y)
        pd.testing.assert_frame_equal(batch.context, expected.context)
        assert batch.inference_context is None
    with pytest.raises(ValueError, match="split"):
        dataset.scoring_data("train")


def test_shuffle_and_composite_keys(spec):
    # Reuse IDs on different dates, then add a tie on the first date.
    rows = pd.read_parquet(spec.uri)
    rows["id"] = "b"
    rows = pd.concat([rows, rows.iloc[[0]].assign(id="a")])
    spec = replace(spec, key=("day", "id"))
    write_rows(spec, rows)
    original = load_dataset(spec)
    write_rows(spec, rows.sample(frac=1, random_state=42))
    shuffled = load_dataset(spec)
    assert shuffled.manifest == original.manifest
    assert shuffled.training_data().train.keys[:2].tolist() == [
        (date(2026, 1, 1), "a"), (date(2026, 1, 1), "b"),
    ]
    for role, batch in shuffled.batches.items():
        pd.testing.assert_frame_equal(batch.X, original.batches[role].X)
        pd.testing.assert_series_equal(batch.y, original.batches[role].y)
        assert batch.context.index.equals(batch.keys)


def test_filter_periods_and_two_column_label(spec):
    rows = pd.read_parquet(spec.uri)
    rows["branch"] = "12"
    rows.loc[[0, 10], "branch"] = "11"
    rows.loc[1, "branch"] = None
    rows["stock"] = 1
    rows.loc[[0, 1, 11], "stock"] = None
    rows["unused"] = "ignored"
    write_rows(spec, rows)
    dataset = load_dataset(replace(
        spec, filters=("branch != '11'", "(price > 0 and stock > 0) or visits == 0"),
        train_period="day >= '2026-01-04' and day < '2026-01-11'",
        label_condition="units > stock",
    ))
    assert dataset.manifest.filtered == ("r01", "r02", "r11", "r12")
    assert dataset.manifest.outside == ("r03",)
    # Even with the first two test days filtered, the cutoff is January 11.
    assert dataset.manifest.excluded == ("r06", "r10")
    assert dataset.manifest.partitions == {
        "train": ("r04", "r05"), "validation": ("r07", "r08", "r09"),
        "test": ("r13", "r14"),
    }
    test = dataset.scoring_data("test")
    assert test.y.tolist() == [1, 0]
    assert tuple(test.X) == spec.features
    assert tuple(test.context) == spec.context
    assert test.inference_context is None


@pytest.mark.parametrize(("column", "value", "message"), [
    ("id", "r11", "duplicate"), ("id", None, "null.*key"), ("day", None, "null.*day"),
])
def test_invalid_keys_and_dates(spec, column, value, message):
    rows = pd.read_parquet(spec.uri)
    rows.loc[0, column] = value
    write_rows(spec, rows)
    with pytest.raises(ValueError, match=message):
        load_dataset(spec)


@pytest.mark.parametrize(("changes", "message"), [
    ({"key": ()}, "key"),
    ({"key": ("id", "id")}, "key"),
    ({"features": ("visits", "units")}, "outcome"),
    ({"label_column": "units"}, "exactly one"),
    ({"label_condition": None}, "exactly one"),
    ({"features": ("missing",)}, "missing"),
    ({"filters": ("branch != '11'",)}, "branch"),
    ({"test_period": "day >= '2026-01-10'"}, "overlap"),
    ({"test_period": "day >= '2026-02-01'"}, "test"),
    ({"validation_start": "2026-01-10"}, "validation"),
    ({"validation_start": "2026-01-02"}, "train"),
    ({"horizon_days": -1}, "horizon_days"),
    ({"split_method": "random"}, "split_method"),
    ({"source": "csv"}, "source"),
])
def test_invalid_spec_or_partitions(spec, changes, message):
    with pytest.raises(ValueError, match=message):
        load_dataset(replace(spec, **changes))


def test_unknown_labels_report_fields_and_count(spec):
    rows = pd.read_parquet(spec.uri)
    rows.loc[[0, 11], "units"] = None
    write_rows(spec, rows)
    with pytest.raises(ValueError, match="2.*units"):
        load_dataset(spec)


def test_horizon_and_watermark(spec):
    assert not load_dataset(replace(spec, horizon_days=0)).manifest.excluded
    assert load_dataset(spec, outcomes_through=date(2026, 1, 15)).manifest.excluded == (
        "r06", "r10",
    )
    with pytest.raises(ValueError, match="2026-01-15"):
        load_dataset(spec, outcomes_through=date(2026, 1, 14))
    assert load_dataset(spec, gap_days=1).manifest.excluded == ("r06", "r10")
    assert load_dataset(spec, gap_days=2).manifest.excluded == ("r05", "r06", "r09", "r10")


def test_backward_windows_and_insufficient_history(spec):
    dataset = load_dataset(spec, correction_days=1, calibration_days=1)
    training = dataset.training_data()
    assert training.train.keys.tolist() == ["r01"]
    assert training.calibration.keys.tolist() == ["r03"]
    assert training.correction.keys.tolist() == ["r05"]
    assert dataset.manifest.excluded == ("r02", "r04", "r06", "r10")
    assert dataset.manifest.excluded_counts == {
        "train": 1, "calibration": 1, "correction": 1, "validation": 1,
    }
    with pytest.raises(ValueError, match="train.*2026-01"):
        load_dataset(spec, correction_days=2, calibration_days=1)


def test_preassigned_periods_keep_the_unfiltered_cutoff(spec):
    rows = pd.read_parquet(spec.uri)
    rows["split"] = ["train"] * 10 + ["test"] * 4
    write_rows(spec, rows)
    data = load_dataset(replace(
        spec, train_period="split == 'train'", test_period="split == 'test'",
        filters=("id != 'r11'",),
    ))
    assert data.manifest.excluded == ("r06", "r10")
    assert data.manifest.partitions["test"] == ("r12", "r13", "r14")


def test_inner_validation_respects_horizon_and_context_is_optional(spec):
    data = load_dataset(replace(spec, context=()), inner_validation_days=2)
    assert data.batches["inner_validation"].keys.tolist() == ["r04", "r05"]
    assert data.training_data().train.keys.tolist() == ["r01", "r02"]
    assert data.manifest.excluded == ("r03", "r06", "r10")
    assert data.scoring_data("test").context is None


def test_filter_can_explicitly_drop_unknown_targets(spec):
    rows = pd.read_parquet(spec.uri)
    rows.loc[0, "units"] = None
    write_rows(spec, rows)
    data = load_dataset(replace(spec, filters=("units is not None",)))
    assert data.manifest.filtered == ("r01",)
    assert data.training_data().train.y.tolist() == [1, 0, 1, 0]


def test_missing_first_test_day_does_not_shift_negated_cutoff(spec):
    rows = pd.read_parquet(spec.uri)
    write_rows(spec, rows[rows["id"] != "r11"])
    dataset = load_dataset(replace(
        spec, test_period="not (day < '2026-01-11' or day >= '2026-01-15')",
    ))
    assert dataset.manifest.excluded == ("r06", "r10")


def test_declared_outcomes_context_and_stopping(spec):
    declared = replace(spec, outcomes=("units",), label_condition="units > visits",
                       inference_context=("price",), outcomes_through="2026-01-15")
    data = load_dataset(declared, inner_validation_days=2)
    assert data.training_data().stopping is data.batches["inner_validation"]
    assert list(data.scoring_data("test").inference_context) == ["price"]
    for change in ({"inference_context": ("units",)}, {"features": ("units",)}):
        with pytest.raises(ValueError, match="outcome"):
            load_dataset(replace(declared, **change))


def test_decimal_comparison_retains_precision(spec):
    from decimal import Decimal

    rows = pd.read_parquet(spec.uri)
    rows["demand"] = Decimal(9007199254740993)
    rows["stock"] = Decimal(9007199254740992)
    write_rows(spec, rows)
    data = load_dataset(replace(spec, label_condition="demand > stock"))
    assert data.scoring_data("test").y.tolist() == [1] * 4

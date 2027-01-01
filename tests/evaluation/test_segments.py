import sys
from datetime import date

import pandas as pd
import pytest

from machine_learning_lib import Batch, Predictions
from machine_learning_lib.evaluation import (
    evaluate,
    segment_digest,
    segment_schema,
    validate_segments,
)
from machine_learning_lib.registry import Registry
from machine_learning_lib.types import ComponentSpec

METRICS = (ComponentSpec("recall_at_1pct_fpr"), ComponentSpec("auc_pr"))


@pytest.fixture
def binary():
    keys = pd.MultiIndex.from_arrays([list("abcdef"), range(1, 7)], names=["id", "event"])
    batch = Batch(
        pd.DataFrame({"price": [11, 22, 33, 44, 55, 66]}, index=keys),
        pd.Series(["N", "Y", "Y", "N", "Y", "N"], index=keys),
        pd.Series([1.5, 2, 4, 98.5, 4, 0], index=keys),
        pd.DataFrame(
            {
                "branch": pd.Categorical(["N", "S", "S", "S", None, "Z"]),
                "day": [date(2026, 1, i) for i in range(1, 7)],
            },
            index=keys,
        ),
    )
    predictions = Predictions(
        pd.DataFrame({"probability": [0.9, 0.9, 0.8, 0.7, 0.6, 0.95]}, index=keys)
    )
    return batch, predictions


def test_named_overlaps_use_one_global_weighted_threshold(binary, monkeypatch):
    from machine_learning_lib.evaluation import _operating_point

    segments = {
        "Selection": {
            "Main": "branch in ['N', 'S'] and price >= 22",
            "Odd": "event in [3, 5]",
            "Free": "id == 'f'",
            "Empty": "day > '2026-01-06'",
        }
    }
    batch, predictions = binary
    assert validate_segments(segments, segment_schema(batch)) == {
        "price", "event", "id", "branch", "day"
    }
    baseline = evaluate(batch, predictions, METRICS, positive_class="Y")
    calls = []
    nearest = _operating_point._nearest

    def count_calls(*args):
        calls.append(len(args[0]))
        return nearest(*args)

    monkeypatch.setattr(_operating_point, "_nearest", count_calls)
    report = evaluate(batch, predictions, METRICS, positive_class="Y", segments=segments)
    assert calls == [6]
    assert report.scalars == baseline.scalars
    assert report.counts == baseline.counts
    pd.testing.assert_frame_equal(
        report.tables["operating_points"], baseline.tables["operating_points"]
    )
    table = report.tables["segments"]
    assert table.definition_digest.unique().tolist() == [segment_digest(segments)]
    assert table.population_rows.eq(6).all()
    assert len(table) == 10
    assert list(table.columns) == [
        "definition_digest", "dimension", "label", "is_missing", "is_reference", "covered_rows",
        "overlap_rows", "missing_rows", "population_rows", "rows", "share", "weight", "metric",
        "version", "direction", "unit", "value", "status", "reason", "policy", "target_fpr",
        "threshold_rule", "tie_break", "threshold", "positive_rows", "negative_rows",
        "positive_weight", "negative_weight", "action_rows", "action_share", "missed_value",
        "fpr_reason", "achieved_fpr", "recall",
    ]
    recall = table[table.metric == "recall_at_1pct_fpr"].set_index("label")
    assert recall.threshold.eq(0.8).all()
    assert recall.loc["all"].is_reference
    assert recall.loc["all"].value == 0.6
    assert recall.loc["Main"].value == 1
    assert recall.loc["Main"].rows == 3
    assert recall.loc["Main"].weight == 104.5
    assert recall.loc["Main"].share == 0.5
    assert recall.loc["Odd"].value == 0.5
    assert recall.loc["Odd"].missed_value == 4
    assert recall.loc["Odd"].action_share == 0.5
    assert pd.isna(recall.loc["Odd"].achieved_fpr)
    assert recall.loc["Odd"].fpr_reason == "no negatives"
    assert recall.loc["Free"].rows == 1
    assert recall.loc["Free"].reason == "zero total weight"
    assert recall.loc["Empty"].rows == 0
    assert recall.loc["Empty"].reason == "empty segment"
    assert recall.loc["Empty"].status == "undefined"
    assert pd.isna(recall.loc["Empty"].value)
    selection = table[~table.is_reference]
    assert selection.covered_rows.eq(5).all()
    assert selection.overlap_rows.eq(1).all()
    assert selection.missing_rows.eq(1).all()


def test_dimension_list_keeps_missing_groups_and_reports_undefined_reasons(binary):
    batch, predictions = binary
    segments = ["branch", "id"]
    report = evaluate(batch, predictions, METRICS, positive_class="Y", segments=segments)
    table = report.tables["segments"]
    branch = table[(table.dimension == "branch") & (table.metric == "recall_at_1pct_fpr")]
    assert branch.rows.sum() == 6
    assert branch.share.sum() == pytest.approx(1)
    assert branch.covered_rows.eq(6).all()
    assert branch.missing_rows.eq(1).all()
    assert branch.overlap_rows.eq(0).all()
    absent = branch[branch.is_missing].iloc[0]
    assert pd.isna(absent.label)
    assert absent.value == 0
    assert absent.missed_value == 4
    assert absent.rows == 1
    negative_only = branch[branch.label == "N"].iloc[0]
    assert negative_only.reason == "no positives"
    assert negative_only.achieved_fpr == 1
    assert negative_only.action_rows == 1
    assert negative_only.positive_rows == 0
    assert table[table.dimension == "id"].label.nunique() == 6
    assert segment_digest(segments) == segment_digest(tuple(segments))
    assert segment_digest(segments) != segment_digest(["branch"])


def test_sparse_multiclass_slices_retain_all_probability_columns():
    matrix = pd.DataFrame([[1, 0, 0], [0, 0.4, 0.6]], columns=["z", "x", "a"])
    predictions = Predictions(pd.DataFrame(index=matrix.index), matrix)
    batch = Batch(pd.DataFrame({"group": ["A", "B"]}), pd.Series(["z", "x"]))
    metrics = (ComponentSpec("macro_f1"), ComponentSpec("accuracy"))
    report = evaluate(batch, predictions, metrics, segments=["group"])
    assert report.scalars == pytest.approx({"macro_f1": 1 / 3, "accuracy": 0.5})
    group = report.tables["segments"].query("label == 'B'").set_index("metric")
    assert group.loc["accuracy"].value == 0
    assert group.loc["macro_f1"].status == "undefined"
    assert "class absent" in group.loc["macro_f1"].reason


def test_project_evaluator_sees_aligned_final_values_and_context(
    example_project, example_batches, example_predictions, monkeypatch
):
    monkeypatch.syspath_prepend(str(example_project / "src"))
    before = set(sys.modules)
    try:
        registry = Registry("example_ml")
        batch = example_batches["test"]
        predictions = (
            registry.lookup("postprocessor", "expected_units")
            .create()
            .transform(example_predictions, None)
        )
        report = evaluate(
            batch,
            predictions,
            (ComponentSpec("unit_errors"),),
            registry=registry,
            segments={"Outcomes": {"Sales": "units > 0", "No sales": "units == 0"}},
        )
        assert report.scalars == {"units_mae": 0.75}
        rows = report.tables["segments"].set_index("label")
        expected = (batch.context.units - predictions.value).abs()
        sales = batch.context.units > 0
        assert rows.loc["Sales"].value == pytest.approx(expected[sales].mean())
        assert rows.loc["No sales"].value == pytest.approx(expected[~sales].mean())
        assert rows.loc["all"].direction == "min"
    finally:
        for module in set(sys.modules) - before:
            if module.split(".")[0] == "example_ml":
                sys.modules.pop(module)


@pytest.mark.parametrize(
    "bad",
    [
        [], {}, "branch", ["branch", "branch"], ["absent"], [2], {"Group": {}},
        {"Group": {"": "price > 0"}}, {"Group": {"invalid": "branch == 2"}},
        {"Group": {"invalid": "probability > 0.4"}}, {"Group": {"invalid": "price.mean()"}},
    ],
)
def test_invalid_segments_rejected_before_scoring(binary, bad):
    batch, _ = binary
    with pytest.raises(ValueError, match="segments"):
        validate_segments(bad, segment_schema(batch))


def test_replay_respects_pinned_threshold_on_population_and_new_groups(binary, monkeypatch):
    import json

    from machine_learning_lib.evaluation import _operating_point

    def unexpected_selection(*args):
        pytest.fail("Replayed operating point must not be selected again")

    monkeypatch.setattr(_operating_point, "_nearest", unexpected_selection)
    batch, predictions = binary
    report = evaluate(
        batch, predictions, METRICS, positive_class="Y", segments=["branch"], threshold=0.9
    )
    point = report.tables["operating_points"].iloc[0].to_dict()
    json.dumps(point, allow_nan=False)
    assert point["threshold"] == 0.9
    assert point["recall"] == report.scalars["recall_at_1pct_fpr"] == 0.2
    table = report.tables["segments"]
    recall = table[table.metric == "recall_at_1pct_fpr"].set_index("label")
    assert recall.threshold.eq(0.9).all()
    assert recall.loc["S"].value == pytest.approx(2 / 6)
    assert recall.loc["S"].missed_value == 4
    assert recall.loc["N"].achieved_fpr == 1
    unavailable = evaluate(
        batch, predictions, METRICS, positive_class="Y", segments=["branch"], threshold=None
    )
    assert unavailable.undefined["recall_at_1pct_fpr"] == "unavailable threshold"
    assert unavailable.tables["segments"].threshold.isna().all()
    json.dumps(unavailable.tables["operating_points"].iloc[0].to_dict(), allow_nan=False)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf"), "0.2", True])
def test_invalid_replay_thresholds(binary, invalid):
    with pytest.raises(ValueError, match="threshold"):
        evaluate(*binary, METRICS, positive_class="Y", threshold=invalid)

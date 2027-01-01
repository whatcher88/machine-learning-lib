"""Checks, ties and notes help to read a ranking. They never change a score or a place."""

import pytest

from machine_learning_lib.ranking import Board, LeaderboardSpec, freeze, judge
from machine_learning_lib.ranking.rules import (
    by_segment,
    failed_segment_gates,
    measured,
    opened,
    within_tie,
)

RULES = {
    "checks": {"total_vs_sales": {"min": -0.1, "max": 0.1}, "worst_store": {"max": 5}},
    "tie_within": 0.01,
    "notes": "The simplest model wins a tie.",
}
BOARD = {"name": "units", "version": 1, "reference": "base"}


def run(error, total=0.0, worst=1.0):
    return {"test/rmse": error, "test/total_vs_sales": total, "test/worst_store": worst}


def judged(*runs, **rules):
    spec = LeaderboardSpec.model_validate({**BOARD, **(rules or RULES)})
    return judge(spec, "rmse", list(runs))


def test_every_failed_check_is_named():
    first, second, third = judged(run(1.0, total=-0.11), run(2.0, total=0.3, worst=9.0), run(3.0))
    assert first["failed_checks"] == ["total_vs_sales"]
    assert second["failed_checks"] == ["total_vs_sales", "worst_store"]
    assert third["failed_checks"] == []


def test_a_limit_itself_passes():
    assert judged(run(1.0, total=0.1, worst=5.0))[0]["failed_checks"] == []


def test_a_score_that_could_not_be_calculated_fails_its_check():
    assert judged({"test/rmse": 1.0, "test/worst_store": 1.0})[0]["failed_checks"] == [
        "total_vs_sales"
    ]


def test_ties_are_measured_from_the_best_run_that_passes():
    runs = judged(run(1.0, total=0.5), run(2.0), run(2.019), run(2.01, total=0.5), run(2.03))
    assert [r["tied_for_first"] for r in runs] == [False, True, True, False, False]


def test_a_run_does_not_tie_with_itself():
    assert [r["tied_for_first"] for r in judged(run(1.0), run(2.0))] == [False, False]
    assert [r["tied_for_first"] for r in judged(run(1.0, total=0.5))] == [False]


def test_a_barred_run_is_not_part_of_the_tie():
    spec = LeaderboardSpec.model_validate({**BOARD, "tie_within": 0.01})
    runs = [run(2.0), run(2.01), run(2.028)]
    plain = judge(spec, "rmse", runs)
    assert judge(spec, "rmse", runs, barred=None) == plain
    assert judge(spec, "rmse", runs, barred=[False] * 3) == plain
    assert [r["tied_for_first"] for r in plain] == [True, True, False]
    # The best is now the second run, and the third is close to it.
    moved = judge(spec, "rmse", runs, barred=[True, False, False])
    assert [r["tied_for_first"] for r in moved] == [False, True, True]


def test_a_board_without_rules_says_nothing():
    spec = LeaderboardSpec.model_validate(BOARD)
    assert judge(spec, "rmse", [run(1.0)]) == [{}]
    assert judged(run(1.0), run(1.0), tie_within=0.01) == [{"tied_for_first": True}] * 2


@pytest.mark.parametrize(
    "rules",
    [
        {"checks": {"rmse": {}}},
        {"checks": {"rmse": {"min": 2, "max": 1}}},
        {"checks": {"rmse": {"above": 1}}},
        {"tie_within": 0},
        {"tie_within": 1},
    ],
)
def test_a_rule_that_cannot_decide_is_refused(rules):
    with pytest.raises(ValueError):
        LeaderboardSpec.model_validate({**BOARD, **rules})


def test_rules_can_change_without_a_new_version(config, plan):
    rules = {**RULES, "checks": {"units_mae": {"max": 3.0}}}
    before, after = freeze(config, plan), freeze({**config, **rules}, plan)
    assert after.comparability_key == before.comparability_key


def test_a_check_needs_a_metric_of_the_board(config, plan):
    with pytest.raises(ValueError, match="total_vs_sales"):
        freeze({**config, **RULES}, plan)


def test_a_value_is_tied_within_a_share_of_the_best():
    assert within_tie(1.25, 1.0, 0.25) and within_tie(-0.75, -1.0, 0.25)
    assert not within_tie(1.26, 1.0, 0.25)
    assert within_tie(2.0, 2.0, None) and not within_tie(2.1, 2.0, None)


BLOCKS = {
    "name": "units",
    "version": 1,
    "reference": "base",
    "dataset": {"source": {"uri": "rows.parquet"}},
    "metrics": {"primary": "rmse", "auxiliary": ["bias"]},
    "segments": {"shelf": "stock <= 1", "none": "stock < 0"},
}


def part(rows, actual, predicted, rmse, bias):
    metrics = {"rmse": rmse, "bias": bias}
    return {"rows": rows, "actual": actual, "predicted": predicted, "metrics": metrics}


SCORES = {
    "low": {
        "all": part(5, 20.0, 16.0, 1.1, -0.2),
        "segments": {"shelf": part(1, 2.0, 9.0, 7.0, 3.5), "none": part(0, None, None, None, None)},
    },
    "even": {
        "all": part(5, 20.0, 20.0, 1.105, 0.0),
        "segments": {"shelf": part(1, 2.0, 2.0, 0.0, 0.0), "none": part(0, None, None, None, None)},
    },
}


def test_the_best_of_each_column_is_marked_and_the_tied_with_it():
    low, even = by_segment(list(SCORES.values()), "rmse", ["none", "shelf"], "min", 0.01)
    assert list(low["segments"]) == ["none", "shelf"]
    assert low["all"] == {"value": 1.1, "rows": 5, "best": True, "tied": False}
    assert even["all"] == {"value": 1.105, "rows": 5, "best": False, "tied": True}
    assert (low["segments"]["shelf"]["best"], even["segments"]["shelf"]["best"]) == (False, True)
    # An undefined value is never the best, and nothing is tied with nothing.
    assert low["segments"]["none"] == {"value": None, "rows": 0, "best": False, "tied": False}
    plain = by_segment(list(SCORES.values()), "bias", ["shelf"], None, 0.01)
    cells = [cell for row in plain for cell in (row["all"], row["segments"]["shelf"])]
    assert not any(cell["best"] or cell["tied"] for cell in cells)


def test_a_gate_on_a_segment_fails_on_a_value_out_of_it_or_undefined():
    gates = Board.model_validate({**BLOCKS, "gates": [
        {"metric": "bias", "min": -0.1},
        {"metric": "bias", "segment": "shelf", "max": 0.5},
        {"metric": "rmse", "segment": "none", "max": 9.0},
    ]}).gates
    values = {("shelf", "bias"): 3.5, ("none", "rmse"): None, (None, "bias"): -9.0}
    assert failed_segment_gates(gates, values) == [
        {"metric": "bias", "segment": "shelf", "value": 3.5, "min": None, "max": 0.5},
        {"metric": "rmse", "segment": "none", "value": None, "min": None, "max": 9.0},
    ]
    assert failed_segment_gates(gates, {("shelf", "bias"): 0.5, ("none", "rmse"): 9.0}) == []
    # A value that is missing fails as an undefined one does.
    assert [gate["value"] for gate in failed_segment_gates(gates, {})] == [None, None]


def test_an_opened_entry_has_the_segments_and_metrics_that_are_asked_for():
    found = opened(SCORES["low"], ["bias", "wape", "rmse"], ["shelf"])
    assert list(found["segments"]) == ["shelf"]
    for each in (found["all"], found["segments"]["shelf"]):
        assert list(each["metrics"]) == ["bias", "rmse"]
    assert found["all"]["rows"] == 5
    assert list(SCORES["low"]["all"]["metrics"]) == ["rmse", "bias"]


def test_a_metric_is_measured_on_the_counted_rows_or_in_a_segment():
    assert measured(SCORES["low"], "bias")
    assert not measured(SCORES["low"], "wape")
    only = {"all": {"metrics": {}}, "segments": {"shelf": {"metrics": {"wape": None}}}}
    assert measured(only, "wape")

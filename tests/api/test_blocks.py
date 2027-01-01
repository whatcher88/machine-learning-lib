"""How ml leaderboard shows a ranking by the blocks of its file, without any run."""

import pandas as pd
import pytest

from machine_learning_lib.api.experiments import _read_blocks, _read_segment_scores
from machine_learning_lib.ranking import Board, judge


@pytest.fixture
def board():
    return Board.model_validate(
        {
            "name": "units",
            "version": 1,
            "reference": "low",
            "dataset": {"source": {"uri": "rows.parquet"}},
            "metrics": {"primary": "rmse", "tie_break": ("mae",), "auxiliary": ("bias", "wape")},
            "segments": {"empty_shelf": "stock <= 0"},
            "gates": (
                {"metric": "bias", "min": -0.1},
                {"metric": "wape", "max": 0.3},
                {"metric": "wape", "segment": "empty_shelf", "max": 0.5},
            ),
            "notes": "Read me first.",
        }
    )


def test_the_metrics_have_their_role_and_every_failed_gate_its_value_and_limits(board):
    # The second row has no wape, so it cannot pass that gate.
    rows = [
        {"metrics": {"test/rmse": 1.0, "test/mae": 1.0, "test/bias": -0.2, "test/wape": 0.4}},
        {"metrics": {"test/rmse": 2.0, "test/mae": 1.0, "test/bias": 9.0}},
    ]
    judged = judge(board.spec, "rmse", [row["metrics"] for row in rows])
    for row, answer in zip(rows, judged, strict=True):
        row.update(answer)
    body = {"rules": board.spec.reading}
    _read_blocks(board, body, rows)
    low = {"metric": "bias", "value": -0.2, "min": -0.1, "max": None}
    high = {"metric": "wape", "value": 0.4, "min": None, "max": 0.3}
    assert [row["failed_gates"] for row in rows] == [[low, high], [{**high, "value": None}]]
    assert not any("failed_checks" in row for row in rows)
    roles = {"rmse": "primary", "mae": "tie_break", "bias": "auxiliary", "wape": "auxiliary"}
    assert body["metrics"] == [{"name": name, "role": role} for name, role in roles.items()]
    # A side that the file leaves out is not shown, and neither is a tie that it does not set.
    shelf = {"metric": "wape", "segment": "empty_shelf", "max": 0.5}
    gates = [{"metric": "bias", "min": -0.1}, {"metric": "wape", "max": 0.3}, shelf]
    assert body["rules"] == {"gates": gates, "notes": "Read me first."}


def test_a_file_without_gates_or_notes_has_no_rules(board):
    plain = board.model_copy(update={"gates": (), "notes": None})
    body, rows = {}, [{"metrics": {"test/rmse": 1.0}}]
    _read_blocks(plain, body, rows)
    assert body["rules"] is None and rows[0]["failed_gates"] == []


def report(*rows):
    """A saved report: run, segment (None for the rows that count), metric and value."""
    return pd.DataFrame(list(rows), columns=["run_id", "segment", "metric", "value"], dtype=object)


def with_gates(board, *gates, **update):
    body = board.model_dump(exclude_none=True)
    return Board.model_validate({**body, "gates": gates, **update})


def test_a_gate_on_a_segment_reads_the_report_of_each_entry(board):
    gated = with_gates(board, {"metric": "bias", "segment": "empty_shelf", "min": -0.1})
    rows = [{"run_id": name} for name in ("low", "at", "none", "unscored")]
    saved = report(
        ("low", None, "bias", 0.0),  # Not the value of the segment.
        ("low", "empty_shelf", "bias", -0.2),
        ("at", None, "bias", -9.0),
        ("at", "empty_shelf", "bias", -0.1),
        ("none", "empty_shelf", "bias", None),
    )
    _read_segment_scores(gated, saved, rows)
    assert [row["segments"] for row in rows] == ["scored"] * 3 + ["not scored yet"]
    for row in rows:
        row["metrics"] = {}
    _read_blocks(gated, {}, rows)
    gate = {"metric": "bias", "segment": "empty_shelf", "min": -0.1, "max": None}
    failed = [row["failed_gates"] for row in rows]
    # A metric that is undefined in the segment cannot pass. An entry without a report fails none.
    assert failed == [[{**gate, "value": -0.2}], [], [{**gate, "value": None}], []]
    assert not any("failed_segment_gates" in row for row in rows)


def test_the_tie_is_measured_from_the_first_entry_that_passes_on_the_segments(board):
    gate = {"metric": "bias", "segment": "empty_shelf", "max": 0.5}
    gated = with_gates(board, gate, tie_within=0.01)
    rows = [
        {"run_id": name, "metrics": {"test/rmse": rmse}}
        for name, rmse in (("first", 2.0), ("second", 2.01), ("third", 2.028))
    ]
    saved = report(*[(row["run_id"], "empty_shelf", "bias", 0.0) for row in rows[1:]],
                   ("first", "empty_shelf", "bias", 3.0))
    _read_segment_scores(gated, saved, rows)
    judged = judge(
        gated.spec,
        "rmse",
        [row["metrics"] for row in rows],
        barred=[bool(row["failed_segment_gates"]) for row in rows],
    )
    # Measured from the first, the third would be too far and the first would be in the tie.
    assert [answer["tied_for_first"] for answer in judged] == [False, True, True]

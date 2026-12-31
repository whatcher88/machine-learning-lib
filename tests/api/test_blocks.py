"""How ml leaderboard shows a ranking by the blocks of its file, without any run."""

import pytest

from machine_learning_lib.api.experiments import _read_blocks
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
    waiting = {"metric": "wape", "segment": "empty_shelf", "max": 0.5, "status": "not scored yet"}
    gates = [{"metric": "bias", "min": -0.1}, {"metric": "wape", "max": 0.3}, waiting]
    assert body["rules"] == {"gates": gates, "notes": "Read me first."}


def test_a_file_without_gates_or_notes_has_no_rules(board):
    plain = board.model_copy(update={"gates": (), "notes": None})
    body, rows = {}, [{"metrics": {"test/rmse": 1.0}}]
    _read_blocks(plain, body, rows)
    assert body["rules"] is None and rows[0]["failed_gates"] == []

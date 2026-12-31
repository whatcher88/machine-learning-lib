"""The rows of a leaderboard, and the one scoring of a table of predictions on them."""

from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib import Predictions
from machine_learning_lib.evaluation import board_rows, score_entry
from machine_learning_lib.evaluation.entry import board_schema, where_columns
from machine_learning_lib.types import BoardSpec

# The answer is stored as whole numbers. t2 has no stock on record and t4 has none left.
ROWS = pd.DataFrame(
    {
        "row_id": ["t3", "t1", "t2", "t4", "v1", "a1"],
        "part": ["test"] * 4 + ["validation", "train"],
        "units": [6, 4, 0, 10, 2, 1],
        "stock": [5.0, 5.0, None, 0.0, 1.0, 1.0],
        "price": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    }
)
FORECAST = pd.DataFrame(
    {"value": [0.0, 5.0, 9.0, 3.0]}, index=pd.Index(["t4", "t3", "t2", "t1"], name="row_id")
)


@pytest.fixture
def board(tmp_path):
    ROWS.to_parquet(tmp_path / "rows.parquet", index=False)
    return BoardSpec(
        name="units", version=1, uri=str(tmp_path / "rows.parquet"), key=("row_id",),
        label="units", label_dtype="float", primary="rmse", test="part == 'test'",
        validation="part == 'validation'", where="stock > 0", auxiliary=("bias", "wape"),
    )


def test_the_rows_of_a_partition_come_in_key_order_with_a_typed_answer(board, tmp_path):
    rows = board_rows(board, "test", columns=())
    assert rows.index.tolist() == ["t1", "t2", "t3", "t4"] and rows.index.name == "row_id"
    assert set(rows.columns) == {"row_id", "units", "stock"} and rows["units"].dtype == "float64"
    assert set(board_rows(board, "test").columns) == set(ROWS.columns)
    assert board_rows(board, "validation", columns=["price"])["price"].tolist() == [5.0]
    ROWS.assign(units=[1, 0, 1, 0, 1, 0]).to_parquet(tmp_path / "sold.parquet", index=False)
    sold = replace(board, uri=str(tmp_path / "sold.parquet"), label_dtype="bool")
    assert board_rows(sold, "test", columns=())["units"].tolist() == [False, True, True, False]


def test_what_the_rows_refuse(board, tmp_path):
    with pytest.raises(ValueError, match="validation"):
        board_rows(replace(board, validation=None), "validation")
    later = {"test": "part == 'later'"}
    for change, message in (({"where": "shelf > 0"}, "shelf"), (later, "no test rows")):
        with pytest.raises(ValueError, match=message):
            board_rows(replace(board, **change), "test")
    ROWS.assign(units=[6, None, 0, 10, 2, 1]).to_parquet(tmp_path / "gap.parquet", index=False)
    with pytest.raises(ValueError, match="1 test rows without an answer"):
        board_rows(replace(board, uri=str(tmp_path / "gap.parquet")), "test")


def test_the_scores_count_the_rows_of_where(board):
    rows = board_rows(board, "test", columns=())
    # The table comes in another order. Only t1 and t3 count: 3 and 5 forecast for 4 and 6.
    report = score_entry(board, rows, FORECAST)
    assert report.scalars == pytest.approx({"rmse": 1.0, "bias": -0.2, "wape": 0.2})
    assert list(report.scalars) == ["rmse", "bias", "wape"]
    assert report.counts == {"rows": 4, "counted_rows": 2}
    assert score_entry(board, rows, Predictions(FORECAST)).scalars == report.scalars
    every = score_entry(replace(board, where=None), rows, FORECAST)
    assert every.counts == {"rows": 4, "counted_rows": 4}
    none = score_entry(replace(board, where="stock > 99"), rows, FORECAST)
    assert none.scalars == {}
    assert none.undefined == dict.fromkeys(("rmse", "bias", "wape"), "no rows")
    # Other keys than those of the rows are refused with both counts.
    with pytest.raises(ValueError, match="entry has 3 rows and the leaderboard has 4"):
        score_entry(board, rows, FORECAST.drop("t4"))
    other = "entry has 4 rows and the leaderboard has 4.*1 .*not on it"
    with pytest.raises(ValueError, match=other):
        score_entry(board, rows, FORECAST.rename(index={"t4": "t9"}))


def test_the_columns_of_the_file_and_of_a_condition(board):
    schema = board_schema(board.uri)
    assert schema["units"] == "BIGINT" and set(schema) == set(ROWS)
    rows = board_rows(board, "test")
    assert where_columns("stock > 0 and price < units", rows) == ["price", "stock", "units"]
    assert where_columns(None, None) == []

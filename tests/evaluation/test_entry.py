"""The rows of a leaderboard, and the one scoring of a table of predictions on them."""

from dataclasses import replace
from math import log

import duckdb
import pandas as pd
import pytest

from machine_learning_lib import Predictions
from machine_learning_lib.evaluation import board_rows, score_entry
from machine_learning_lib.evaluation.entry import (
    board_schema,
    saved_predictions,
    segment_columns,
    segment_definition,
    where_columns,
)
from machine_learning_lib.tasks.aggregation import summarize_segments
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


# Stored as 0 and 1 and read as bool. flag is a whole number and day has no value in any row.
SOLD = pd.DataFrame(
    {
        "row_id": ["t1", "t2", "t3", "t4"],
        "part": ["test"] * 4,
        "sold": [1, 0, 1, 0],
        "flag": [1, 1, 2, None],
        "day": pd.Series([None] * 4, dtype=object),
    }
).astype({"flag": "Int64"})
CHANCE = pd.DataFrame(
    {"probability": [0.9, 0.1, 0.8, 0.2]}, index=pd.Index(SOLD["row_id"], name="row_id")
)


@pytest.fixture
def sold(tmp_path):
    with duckdb.connect() as db:
        db.register("sold", SOLD)
        query = "SELECT * REPLACE (day::DATE AS day) FROM sold"
        db.execute(f"COPY ({query}) TO '{tmp_path / 'sold.parquet'}' (FORMAT parquet)")
    return BoardSpec(
        name="sold", version=1, uri=str(tmp_path / "sold.parquet"), key=("row_id",), label="sold",
        label_dtype="bool", primary="brier_score", test="part == 'test'",
    )


@pytest.mark.parametrize(
    ("where", "counted"),
    [
        ("sold == 1", 2),
        ("sold != 1", 2),
        ("sold > 0", 2),
        ("sold in (0,)", 2),
        ("sold == flag", 1),
        ("day > '2026-01-01'", 0),
        ("day == '2026-01-01' or flag == 1", 2),
        ("not (day < '2026-01-01')", 0),
    ],
)
def test_where_reads_the_types_of_the_file_also_when_scoring(sold, where, counted):
    board = replace(sold, where=where)
    rows = board_rows(board, "test", columns=())
    assert score_entry(board, rows, CHANCE).counts == {"rows": 4, "counted_rows": counted}
    assert set(where_columns(where, rows)) <= {"sold", "flag", "day"}


def test_a_table_without_recorded_types_is_read_by_what_it_holds(board):
    rows = board_rows(board, "test", columns=())
    plain = pd.DataFrame(rows.to_dict("series"))
    assert rows.attrs["types"] == {"row_id": "VARCHAR", "units": "BIGINT", "stock": "DOUBLE"}
    assert not plain.attrs
    assert score_entry(board, plain, FORECAST).scalars == score_entry(board, rows, FORECAST).scalars
    assert where_columns("stock > 0", plain) == ["stock"]


def test_refusals_of_a_condition_without_a_table_and_of_a_wrong_answer(sold):
    with pytest.raises(ValueError, match="metrics.where"):
        where_columns("sold == 1", None)
    with pytest.raises(ValueError, match="leaderboard sold.*test rows.*bool"):
        board_rows(replace(sold, label="flag", where=None, test="flag is not None"), "test")


def test_the_order_of_the_classes_of_an_entry_changes_no_score(tmp_path):
    # t1 and t2 give two classes the same chance, so the first of the two wins the tie.
    keys = pd.Index(["t1", "t2", "t3"], name="row_id")
    table = pd.DataFrame({"row_id": keys, "part": "test", "size": [0, 2, 1]})
    table.to_parquet(tmp_path / "sizes.parquet", index=False)
    board = BoardSpec(
        name="sizes", version=1, uri=str(tmp_path / "sizes.parquet"), key=("row_id",), label="size",
        label_dtype="int", primary="log_loss", test="part == 'test'",
        auxiliary=("accuracy", "macro_f1"),
    )
    rows = board_rows(board, "test", columns=())
    chances = pd.DataFrame(
        {0: [0.4, 0.2, 0.1], 1: [0.4, 0.4, 0.8], 2: [0.2, 0.4, 0.1]}, index=keys
    )

    def scores(classes):
        entry = Predictions(pd.DataFrame(index=keys), chances[classes])
        return score_entry(board, rows, entry).scalars

    # In sorted order t1 is a hit and t2 is not.
    assert scores([0, 1, 2])["accuracy"] == pytest.approx(2 / 3)
    assert scores([2, 1, 0]) == scores([1, 2, 0]) == scores([0, 1, 2])


def test_a_repeated_key_is_refused_before_the_keys_are_matched(board):
    rows = board_rows(board, "test", columns=())
    twice = pd.concat([FORECAST, FORECAST.loc[["t1"]]])
    # The entry also lacks t4, and the repeated key is what it says.
    for entry in (twice, twice.drop("t4")):
        with pytest.raises(ValueError, match="Expected unique row keys"):
            score_entry(board, rows, entry)
    with pytest.raises(ValueError, match="Expected unique row keys"):
        score_entry(board, pd.concat([rows, rows.loc[["t1"]]]), FORECAST)
    # Both counts stay right when some keys match and others do not.
    other = FORECAST.rename(index={"t4": "t9"}).drop("t3")
    message = (
        "The entry has 3 rows and the leaderboard has 4: 2 rows of the leaderboard have no "
        "prediction and 1 predictions are not on it"
    )
    with pytest.raises(ValueError, match=message):
        score_entry(board, rows, other)


def test_a_missing_or_repeated_key_in_the_rows_is_refused(board, tmp_path):
    changes = {
        "null row key": ["t3", None, "t2", "t4", "v1", "a1"],
        "duplicate row keys": ["t3", "t3", "t2", "t4", "v1", "a1"],
    }
    for reason, keys in changes.items():
        ROWS.assign(row_id=keys).to_parquet(tmp_path / "keys.parquet", index=False)
        changed = replace(board, uri=str(tmp_path / "keys.parquet"))
        with pytest.raises(ValueError, match=rf"leaderboard units has .*{reason} in .*row_id"):
            board_rows(changed, "test")
        # Only the scored rows matter.
        assert board_rows(changed, "validation").index.tolist() == ["v1"]


def test_a_key_of_two_columns_puts_the_predictions_in_order(board, tmp_path):
    # Every value of one column is in two rows, so only the pair names a row.
    rows = pd.DataFrame(
        {
            "shop": ["b", "a", "b", "a"], "day": [1, 2, 2, 1], "part": "test",
            "units": [6, 4, 0, 10], "stock": [5, 5, 5, 0],
        }
    )
    rows.to_parquet(tmp_path / "pairs.parquet", index=False)
    pairs = replace(board, uri=str(tmp_path / "pairs.parquet"), key=("shop", "day"))
    table = board_rows(pairs, "test", columns=())
    assert table.index.tolist() == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    keys = pd.MultiIndex.from_tuples([("b", 2), ("a", 1), ("b", 1), ("a", 2)], names=pairs.key)
    entry = pd.DataFrame({"value": [0.0, 99.0, 5.0, 3.0]}, index=keys)
    # Three rows count: 3, 5 and 0 forecast for 4, 6 and 0.
    report = score_entry(pairs, table, entry)
    assert report.counts == {"rows": 4, "counted_rows": 3}
    assert report.scalars == pytest.approx({"rmse": (2 / 3) ** 0.5, "bias": -0.2, "wape": 0.2})
    other = entry.set_axis(pd.MultiIndex.from_tuples([*keys[:3], ("a", 9)], names=pairs.key))
    with pytest.raises(ValueError, match="1 rows .* have no prediction and 1 predictions"):
        score_entry(pairs, table, other)


@pytest.mark.parametrize("classes", [[False, True], [True, False]])
@pytest.mark.parametrize("where", [None, "row_id in ('t1', 't2')"])
def test_a_class_matrix_of_true_and_false_is_scored_in_any_order(sold, classes, where):
    # Two columns of true and false look like a mask of the rows. The answers are 1, 0, 1 and 0.
    board = replace(sold, where=where, auxiliary=("accuracy", "log_loss", "macro_f1"))
    rows = board_rows(board, "test", columns=())
    chance = [0.9, 0.5, 0.3, 0.2]
    chances = {True: chance, False: [0.1, 0.5, 0.7, 0.8]}
    matrix = pd.DataFrame({label: chances[label] for label in classes}, index=CHANCE.index)
    entry = Predictions(pd.DataFrame({"probability": chance}, index=CHANCE.index), matrix)
    # The tie of t2 goes to False, the first in sorted order. t3 is the only miss.
    expected = {
        "brier_score": (0.01 + 0.25 + 0.49 + 0.04) / 4,
        "accuracy": 3 / 4,
        "log_loss": -(log(0.9) + log(0.5) + log(0.3) + log(0.8)) / 4,
        "macro_f1": (2 * 2 / (2 + 3) + 2 * 1 / (2 + 1)) / 2,
    }
    if where:  # t1 and t2, both hits.
        expected = {"brier_score": 0.13, "accuracy": 1.0, "macro_f1": 1.0}
        expected["log_loss"] = -(log(0.9) + log(0.5)) / 2
    assert score_entry(board, rows, entry).scalars == pytest.approx(expected)


def test_a_table_of_two_rows_with_true_and_false_classes_is_scored(sold):
    board = replace(sold, test="row_id in ('t1', 't2')", auxiliary=("accuracy",))
    rows = board_rows(board, "test", columns=())
    fields = CHANCE.iloc[:2]
    for classes in ([False, True], [True, False]):
        chances = {True: [0.9, 0.1], False: [0.1, 0.9]}
        matrix = pd.DataFrame({label: chances[label] for label in classes}, index=fields.index)
        report = score_entry(board, rows, Predictions(fields, matrix))
        assert report.scalars == pytest.approx({"brier_score": 0.01, "accuracy": 1.0})


def test_classes_of_several_types_have_one_order(sold):
    board = replace(sold, auxiliary=("accuracy",))
    rows = board_rows(board, "test", columns=())
    for extra in (2, "other"):
        for classes in ([False, True, extra], [extra, True, False]):
            chances = {False: 0.2, True: 0.5, extra: 0.3}
            matrix = pd.DataFrame({c: [chances[c]] * 4 for c in classes}, index=CHANCE.index)
            report = score_entry(board, rows, Predictions(CHANCE, matrix))
            assert report.scalars["accuracy"] == 0.5


SEGMENTS = (("empty_shelf", "stock <= 0"), ("dear", "price >= 3"), ("none", "price > 9"))


def test_the_segments_are_scored_on_all_the_rows_of_the_partition(board):
    board = replace(board, segments=SEGMENTS)
    rows = board_rows(board, "test")
    report = score_entry(board, rows, FORECAST)
    assert report.scalars["rmse"] == pytest.approx(1.0)  # where still decides the metrics
    table = report.tables["segments"]
    assert set(table["definition_digest"]) == {segment_definition(SEGMENTS)}
    assert set(table["population_rows"]) == {4}
    got = {
        (r.dimension, r.label, r.metric): (r.rows, r.actual, r.predicted, r.value, r.status)
        for r in table.itertuples()
    }
    assert got["all", "all", "rmse"] == (2, 10.0, 8.0, pytest.approx(1.0), "ok")
    assert got["all", "all", "bias"][3] == pytest.approx(-0.2)
    assert got["segment", "empty_shelf", "rmse"] == (1, 10.0, 0.0, pytest.approx(10.0), "ok")
    assert got["segment", "empty_shelf", "bias"][3] == pytest.approx(-1.0)
    # t2 has no stock on record and t4 has none: where leaves both out, the segment keeps them.
    assert got["segment", "dear", "rmse"] == (2, 10.0, 9.0, pytest.approx(90.5**0.5), "ok")
    assert got["segment", "dear", "wape"][3] == pytest.approx(1.9)
    assert got["segment", "none", "rmse"][0] == 0
    assert got["segment", "none", "rmse"][4] == "undefined"
    assert table.loc[table["dimension"] == "all", "is_reference"].all()
    whole = table[table["is_reference"]]
    assert set(whole["share"]) == {0.5} and set(whole["covered_rows"]) == {2}
    assert "segments" not in score_entry(replace(board, segments=()), rows, FORECAST).tables


def test_a_problem_in_the_segments_does_not_lose_the_metrics(board):
    board = replace(board, segments=SEGMENTS)
    rows = board_rows(board, "test", columns=())  # no price column
    with pytest.warns(UserWarning, match="The segments of units were not scored: segments.dear: "):
        report = score_entry(board, rows, FORECAST)
    assert report.scalars["rmse"] == pytest.approx(1.0) and "segments" not in report.tables


def test_the_columns_and_the_digest_of_the_segments(board):
    assert segment_columns(replace(board, segments=SEGMENTS)) == ("price", "stock")
    assert segment_columns(board) == ()
    assert segment_definition(SEGMENTS) == segment_definition(reversed(SEGMENTS))
    assert segment_definition(SEGMENTS) != segment_definition(SEGMENTS[:2])


def test_a_segment_whose_answer_adds_up_to_zero_has_no_bias(board):
    board = replace(board, segments=(("unknown", "stock is None"),))
    table = score_entry(board, board_rows(board, "test"), FORECAST).tables["segments"]
    found = table[table["label"] == "unknown"].set_index("metric")
    assert set(found["rows"]) == {1} and set(found["actual"]) == {0.0}
    assert found.loc["rmse", "value"] == pytest.approx(9.0) and found.loc["rmse", "status"] == "ok"
    for name in ("bias", "wape"):
        assert found.loc[name, "status"] == "undefined" and found.loc[name, "reason"]


@pytest.mark.parametrize(
    ("condition", "count"),
    [
        ("day > '2026-01-01'", 0),
        ("day == '2026-01-01' or flag == 1", 2),
        ("not (day < '2026-01-01')", 0),
        ("sold == 1", 2),
    ],
)
def test_a_segment_reads_the_types_of_the_file(sold, condition, count):
    board = replace(sold, segments=(("some", condition),))
    rows = board_rows(board, "test", columns=segment_columns(board))
    table = score_entry(board, rows, CHANCE).tables["segments"]
    assert table.loc[table["label"] == "some", "rows"].tolist() == [count]


def test_the_sums_of_a_true_or_false_answer(sold):
    board = replace(sold, auxiliary=("accuracy",), segments=(("sales", "sold == 1"),))
    rows = board_rows(board, "test", columns=())
    matrix = pd.DataFrame({True: CHANCE["probability"], False: 1 - CHANCE["probability"]})
    table = score_entry(board, rows, Predictions(CHANCE, matrix)).tables["segments"]
    sums = table.drop_duplicates("label").set_index("label")[["actual", "predicted"]]
    assert sums.loc["all"].tolist() == pytest.approx([2, 2.0])
    assert sums.loc["sales"].tolist() == pytest.approx([2, 1.7])
    # A class matrix alone has no number to add up.
    board = replace(board, primary="accuracy", auxiliary=())
    entry = Predictions(pd.DataFrame(index=CHANCE.index), matrix)
    table = score_entry(board, rows, entry).tables["segments"]
    assert table["value"].tolist() == [1.0, 1.0]
    assert table["actual"].tolist() == table["predicted"].tolist() == [None, None]


def test_the_segments_use_the_threshold_of_the_rows_that_count(sold):
    # On t1 and t2 the threshold is 0.9. All four rows alone would choose 0.8 and find both sales.
    board = replace(
        sold, where="row_id in ('t1', 't2')", auxiliary=("recall_at_1pct_fpr",),
        segments=(("every", "row_id is not None"),),
    )
    report = score_entry(board, board_rows(board, "test", columns=()), CHANCE)
    table = report.tables["segments"].query("metric == 'recall_at_1pct_fpr'").set_index("label")
    assert table["threshold"].tolist() == [0.9, 0.9]
    assert table["value"].to_dict() == {"all": 1.0, "every": 0.5}


def test_the_segments_are_scored_also_when_no_row_counts(board, sold):
    board = replace(board, where="stock > 99", segments=SEGMENTS)
    report = score_entry(board, board_rows(board, "test"), FORECAST)
    assert report.scalars == {} and set(report.undefined.values()) == {"no rows"}
    table = report.tables["segments"].query("metric == 'rmse'").set_index("label")
    assert table["rows"].to_dict() == {"all": 0, "empty_shelf": 1, "dear": 2, "none": 0}
    assert table.loc["all", "reason"] == "no rows"
    assert table.loc["dear", "value"] == pytest.approx(90.5**0.5)
    # No row chooses a threshold, so a metric that needs one has no value in any segment.
    board = replace(
        sold, where="sold > 1", auxiliary=("recall_at_1pct_fpr",), segments=(("s", "flag == 1"),)
    )
    rows = board_rows(board, "test", columns=segment_columns(board))
    report = score_entry(board, rows, CHANCE)
    assert set(report.tables) == {"segments"}
    table = report.tables["segments"].set_index(["label", "metric"])
    assert table.loc[("s", "brier_score"), "value"] == pytest.approx(0.01)
    assert table.loc[("s", "recall_at_1pct_fpr"), "reason"] == "unavailable threshold"


def test_the_folds_keep_the_actual_and_average_the_predicted(board):
    board = replace(board, segments=SEGMENTS)
    rows = board_rows(board, "test")
    frames = [
        score_entry(board, rows, entry).tables["segments"].assign(split="test", point_id="p")
        for entry in (FORECAST, FORECAST + 1)
    ]
    table = summarize_segments(frames).query("metric == 'rmse'").set_index("label")
    # The two folds forecast 8 and 10 for the rows that count, and 9 and 11 for the dear ones.
    assert table["actual"].to_dict() == {"all": 10, "empty_shelf": 10, "dear": 10, "none": 0}
    assert table["predicted"].to_dict() == {"all": 9, "empty_shelf": 0.5, "dear": 10, "none": 0}
    without = [frame.drop(columns=["actual", "predicted"]) for frame in frames]
    expected = summarize_segments(frames).drop(columns=["actual", "predicted"])
    pd.testing.assert_frame_equal(summarize_segments(without), expected)


@pytest.mark.parametrize("kind", ["int8", "int32", "int64"])
@pytest.mark.parametrize("key", [("id",), ("id", "day")])
def test_the_segments_are_scored_with_a_key_of_narrow_whole_numbers(board, tmp_path, kind, key):
    # pandas widens a single narrow key when it becomes the index, and not the column.
    rows = pd.DataFrame(
        {"id": [3, 1, 2], "day": [1, 1, 2], "units": [6, 4, 0], "stock": [5, 0, 0]}
    ).astype({"id": kind})
    rows.to_parquet(tmp_path / "narrow.parquet", index=False)
    board = replace(
        board, uri=str(tmp_path / "narrow.parquet"), key=key, test="units >= 0", validation=None,
        segments=(("empty_shelf", "stock <= 0"), ("late", "id > 1"), ("same", "id == day")),
    )
    table = board_rows(board, "test")
    assert table["id"].dtype == kind
    entry = pd.DataFrame({"value": [4.0, 1.0, 6.0]}, index=table.index)
    found = score_entry(board, table, entry).tables["segments"].query("metric == 'rmse'")
    assert found.set_index("label")["rows"].to_dict() == {
        "all": 1, "empty_shelf": 2, "late": 2, "same": 2
    }
    assert found.set_index("label").loc["late", "value"] == pytest.approx(0.5**0.5)


def test_classes_without_an_order_do_not_hide_that_no_row_counts(sold):
    # A number and a tuple cannot be compared, so these classes cannot be sorted.
    matrix = pd.DataFrame(0.5, index=CHANCE.index, columns=pd.Index([1, (2, 3)], dtype=object))
    entry = Predictions(CHANCE, matrix)
    board = replace(sold, where="sold > 1", auxiliary=("accuracy",))
    rows = board_rows(board, "test", columns=())
    report = score_entry(board, rows, entry)
    assert report.scalars == {} and report.tables == {}
    assert report.undefined == dict.fromkeys(("brier_score", "accuracy"), "no rows")
    assert report.counts == {"rows": 4, "counted_rows": 0}
    # With segments, the classes cost only the segments.
    with pytest.warns(UserWarning, match="The segments of sold were not scored"):
        report = score_entry(replace(board, segments=(("s", "sold == 1"),)), rows, entry)
    assert set(report.undefined.values()) == {"no rows"} and report.tables == {}


def stored(predictions):
    """The predictions table that a run saves."""
    frame = predictions.fields.copy()
    if predictions.probabilities is not None:
        frame = frame.join(predictions.probabilities.add_prefix("probability."))
    return frame


def same_report(board, rows, by_hand):
    """Score the saved table and the predictions built by hand, and return the saved ones."""
    saved = saved_predictions(stored(by_hand), board)
    found, expected = score_entry(board, rows, saved), score_entry(board, rows, by_hand)
    assert found.scalars == expected.scalars and found.scalars
    pd.testing.assert_frame_equal(found.tables["segments"], expected.tables["segments"])
    return saved


def test_a_saved_table_of_a_regression_gives_the_predictions_back(board):
    board = replace(board, segments=(("cheap", "price < 3"),))
    saved = same_report(board, board_rows(board, "test"), Predictions(FORECAST))
    assert saved.probabilities is None and list(saved.fields) == ["value"]


def test_a_saved_table_of_a_binary_model_gives_the_predictions_back(sold):
    first = (("first", "row_id in ('t1', 't2')"),)
    board = replace(sold, primary="brier_score", auxiliary=(), segments=first)
    rows = board_rows(board, "test")
    fields = pd.DataFrame(
        {"probability": [0.9, 0.2, 0.6, 0.4], "label": [True, False, True, False]},
        index=rows.index,
    )
    saved = same_report(board, rows, Predictions(fields))
    assert saved.probabilities is None and list(saved.fields) == ["probability", "label"]


@pytest.mark.parametrize(
    ("dtype", "classes"),
    [("int", [0, 1, 2]), ("float", [0.0, 1.0, 2.0]), ("bool", [False, True])],
)
def test_a_saved_class_matrix_has_the_classes_in_the_type_of_the_answer(
    board, tmp_path, dtype, classes
):
    answers = [classes[i % len(classes)] for i in range(len(ROWS))]
    ROWS.assign(units=answers).to_parquet(tmp_path / "classes.parquet", index=False)
    board = replace(
        board, uri=str(tmp_path / "classes.parquet"), label_dtype=dtype, where=None,
        primary="log_loss", auxiliary=("accuracy",), segments=(("cheap", "price < 3"),),
    )
    rows = board_rows(board, "test")
    chances = [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.6, 0.3, 0.1]]
    if len(classes) == 2:
        chances = [[0.8, 0.2], [0.1, 0.9], [0.3, 0.7], [0.6, 0.4]]
    matrix = pd.DataFrame(chances, columns=classes, index=rows.index)
    fields = pd.DataFrame({"label": [classes[0]] * len(rows)}, index=rows.index)
    saved = same_report(board, rows, Predictions(fields, matrix))
    assert list(saved.fields) == ["label"]
    found = saved.probabilities.columns.tolist()
    assert found == classes and [type(c) for c in found] == [type(c) for c in classes]

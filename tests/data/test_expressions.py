from datetime import date

import duckdb
import pandas as pd
import pytest

from machine_learning_lib.data.expressions import parse_condition


@pytest.fixture
def rows(example_request):
    frame = pd.read_parquet(example_request.dataset.uri).iloc[:5].copy()
    frame["branch"] = ["11", "12", "12", "O'Brien", None]
    frame["stock"] = [3, 3, 3, 0, 0]
    frame.loc[2, "units"] = None
    frame["promo"] = pd.array([True, False, None, True, False], dtype="boolean")
    return frame


@pytest.mark.parametrize(("source", "expected"), [
    ("branch != '11'", [False, True, True, True, None]),
    ("branch in ['11', \"O'Brien\"]", [True, False, False, True, None]),
    ("not (branch not in ('12', '13'))", [False, True, True, False, None]),
    ("branch is None or branch == '11'", [True, False, False, False, True]),
    ("branch is not null and units >= 0", [True, True, None, True, False]),
    ("(price > 0 and stock > 0) or visits == 6", [True, True, True, True, False]),
    ("units > stock", [False, False, None, True, False]),
    ("not (units < 0 or branch == '11')", [False, True, None, True, None]),
    ("day < '2026-01-03' and visits > -1", [True, True, False, False, False]),
    ("day in ['2026-01-01', '2026-01-05']", [True, False, False, False, True]),
    ("promo", [True, False, None, True, False]),
    ("not promo", [False, True, None, False, True]),
    ("promo and stock > 0", [True, False, None, False, False]),
])
def test_duckdb_frame_parity(rows, source, expected):
    with duckdb.connect() as db:
        db.register("sample", rows)
        schema = {name: str(kind) for name, kind, *_ in db.execute("FROM sample").description}
        rule = parse_condition(source, schema)
        sql, params = rule.to_sql()
        result = db.execute(f"SELECT {sql} FROM sample", params).fetchall()
    assert [value for value, in result] == expected
    pd.testing.assert_series_equal(
        rule.evaluate(rows), pd.Series(expected, index=rows.index, dtype="boolean"),
        check_names=False,
    )
    if "O'Brien" in source:
        assert "O'Brien" not in sql and "O'Brien" in params
    if "2026-01-01" in source:
        assert params[0] == date(2026, 1, 1)


@pytest.mark.parametrize("source", [
    "unknown > 0", "id == 11", "visits == id", "day >= 'yesterday'",
    "id in [1, 2]", "id == None", "id.startswith('r')", "visits + 1 > 5",
    "id in []", "visits", "visits > 0; 1", "0 < visits < 10",
])
def test_invalid_conditions(source):
    with pytest.raises(ValueError):
        parse_condition(source, {"id": "VARCHAR", "visits": "BIGINT", "day": "DATE"})


@pytest.mark.parametrize("expression", ["x > 0", "x is null", "x is not null", "not (x > 0)"])
def test_ieee_nan_is_missing_in_both_readers(expression):
    with duckdb.connect() as db:
        db.execute("CREATE TABLE sample AS SELECT 'NaN'::DOUBLE AS x")
        rule = parse_condition(expression, {"x": "DOUBLE"})
        sql, params = rule.to_sql()
        value = db.execute(f"SELECT {sql} FROM sample", params).fetchone()[0]
        frame = db.execute("FROM sample").df()
        actual = rule.evaluate(frame).iloc[0]
        assert (None if pd.isna(actual) else bool(actual)) == value

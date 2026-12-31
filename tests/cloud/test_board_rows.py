"""Where a SageMaker job reads the rows of its leaderboard."""

import pytest

from machine_learning_lib.backends.cloud.worker import board_file


def test_where_a_job_finds_the_rows_of_its_leaderboard(tmp_path):
    snapshot, fetched = tmp_path / "snapshot.parquet", []
    plan = {"dataset": {"uri": "/data/rows.parquet"}, "board": None}

    def fetch(uri):
        fetched.append(uri)
        return tmp_path / "board.parquet"

    assert board_file(plan, snapshot, fetch) is None
    # The plan of a config without a leaderboard has no board key at all.
    assert board_file({"dataset": plan["dataset"]}, snapshot, fetch) is None
    same = {**plan, "board": {"uri": "/data/rows.parquet"}}
    assert board_file(same, snapshot, fetch) == snapshot and not fetched
    other = {
        **plan,
        "board": {"uri": "/cache/rows.parquet"},
        "board_uri": "s3://example/board/rows.parquet",
    }
    assert board_file(other, snapshot, fetch) == tmp_path / "board.parquet"
    assert fetched == ["s3://example/board/rows.parquet"]
    with pytest.raises(ValueError, match="S3"):
        board_file({**plan, "board": {"uri": "/elsewhere/rows.parquet"}}, snapshot, fetch)

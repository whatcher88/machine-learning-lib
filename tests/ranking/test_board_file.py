"""A leaderboard file with a metrics block, and the plain rules that the ranking reads from it."""

import pytest

from machine_learning_lib.ranking import LeaderboardSpec, leaderboard_spec, read_blocks

FILE = {
    "name": "units", "version": 4, "reference": "production",
    "budget": {"backend": "any", "seconds_per_run": 1800},
    "dataset": {"source": {"uri": "rows.parquet", "test": "part == 'test'"}},
    "metrics": {
        "where": "stock > 0", "primary": "rmse", "tie_break": ["mae"],
        "auxiliary": ["bias", "wape"],
    },
    "segments": {"empty_shelf": "stock <= 0"},
    "gates": [
        {"metric": "bias", "min": -0.1, "max": 0.1},
        {"metric": "bias", "segment": "empty_shelf", "max": 0.5},
    ],
    "tie_within": 0.01, "notes": "Read me first.",
}
OLD = {
    "name": "units", "version": 1, "reference": "mae", "vary": ["trainer.seed"],
    "checks": {"r2": {"min": 0.5}},
}


def test_a_file_with_blocks_is_also_the_plain_rules_of_today():
    plain = {k: FILE[k] for k in ("name", "version", "reference", "budget", "tie_within", "notes")}
    plain.update(compare="test_rows", checks={"bias": {"min": -0.1, "max": 0.1}})
    assert leaderboard_spec(FILE) == LeaderboardSpec.model_validate(plain)
    board = read_blocks(FILE)
    assert board.spec == leaderboard_spec(FILE) and board.names == ("rmse", "mae", "bias", "wape")
    assert [gate.segment for gate in board.gates] == [None, "empty_shelf"]
    # A file without a metrics block is read as before, and it cannot have the new blocks.
    assert leaderboard_spec(OLD) == LeaderboardSpec.model_validate(OLD) and read_blocks(OLD) is None
    with pytest.raises(ValueError, match="gates.*metrics"):
        leaderboard_spec({**OLD, "gates": [{"metric": "r2", "max": 1.0}]})


def test_the_file_can_say_the_key_and_the_answer():
    label = {"definition": "units", "dtype": "int"}
    data = {**FILE["dataset"], "key": ["day", "row_id"], "label": label}
    dataset = read_blocks({**FILE, "dataset": data}).dataset
    assert dataset.key == ("day", "row_id") and dataset.label.model_dump() == label
    plain = read_blocks(FILE).dataset
    assert (plain.key, plain.label, plain.source.validation) == (None, None, None)
    for change in ({"key": []}, {"key": "row_id"}, {"label": {**label, "dtype": "text"}}):
        with pytest.raises(ValueError, match="dataset"):
            read_blocks({**FILE, "dataset": {**data, **change}})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"checks": {"bias": {"max": 1.0}}, "compare": "recipe"}, r"checks.*compare"),
        ({"vary": ["trainer.seed"]}, "vary"),
        ({"gates": [{"metric": "r2", "max": 1.0}]}, "r2"),
        ({"gates": [{"metric": "bias", "segment": "north", "max": 1.0}]}, "north"),
        ({"gates": [{"metric": "bias"}]}, "A gate needs"),
        ({"gates": [{"metric": "bias", "min": 0.2, "max": 0.1}]}, "min of a gate is above its max"),
        ({"dataset": {**FILE["dataset"], "keys": ["row_id"]}}, r"dataset\.keys\n\s+Extra inputs"),
        ({"metrics": {**FILE["metrics"], "were": "stock > 0"}}, r"metrics\.were\n\s+Extra inputs"),
        (
            {"dataset": {"source": {"uri": "rows.parquet", "train": "part == 'train'"}}},
            r"dataset\.source\.train\n\s+Extra inputs",
        ),
        ({"gates": [{"metric": "bias", "max": 1.0, "level": 1}]}, r"gates\.0\.level\n\s+Extra"),
        ({"gates": [{"metric": "bias", "max": 1.0}, {"metric": "bias", "min": 0.0}]}, "two gates"),
        ({"metrics": {"primary": "rmse", "auxiliary": ["rmse"]}, "gates": []}, "rmse"),
    ],
)
def test_what_a_file_with_blocks_refuses(change, message):
    with pytest.raises(ValueError, match=message):
        leaderboard_spec({**FILE, **change})

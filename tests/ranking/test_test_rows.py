"""A leaderboard can compare finished forecasts that share nothing but their test rows."""

from copy import deepcopy

import pytest

from machine_learning_lib.ranking import freeze
from machine_learning_lib.results._tables import digest


@pytest.fixture
def by_rows(config, plan):
    config = {k: v for k, v in config.items() if k != "vary"}
    return freeze({**config, "compare": "test_rows"}, plan)


def _change(plan, path, value):
    changed = deepcopy(plan)
    node = changed
    *parents, field = path.split(".")
    for name in parents:
        node = node[name]
    node[field] = value
    return changed


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("snapshot", "another-file"),
        ("dataset.features", ["visits"]),
        ("dataset.train_period", "day < '2026-01-02'"),
        ("pipeline.estimator", {"name": "random_forest_classifier", "parameters": {}}),
        ("pipeline.postprocessors", []),
        ("trainer.seed", 99),
        ("model_name", "other"),
        ("components_package", "renamed"),
    ],
)
def test_the_model_and_its_training_data_may_change(by_rows, plan, path, value):
    assert by_rows.matches(_change(plan, path, value))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("project_name", "another-project"),
        ("problem", "regression"),
        ("fingerprints.scoring", "other rows or other answers"),
        ("fingerprints.evaluation", "other measures"),
        ("options.score_on", "validation"),
        # The example measures with its own evaluator, which lives in this package.
        ("package_digest", "a-later-build"),
    ],
)
def test_the_test_and_its_measures_may_not_change(by_rows, plan, path, value):
    assert not by_rows.matches(_change(plan, path, value))


def test_the_board_survives_a_change_in_its_reference(config, plan, by_rows):
    config = {k: v for k, v in config.items() if k != "vary"}
    rebuilt = _change(_change(plan, "snapshot", "prepared again"), "trainer.seed", 99)
    again = freeze({**config, "compare": "test_rows"}, rebuilt)
    assert again.comparability_key == by_rows.comparability_key
    assert freeze(config, rebuilt).comparability_key != freeze(config, plan).comparability_key


def test_vary_has_no_meaning_when_only_the_test_is_fixed(config, plan):
    with pytest.raises(ValueError, match="vary"):
        freeze({**config, "compare": "test_rows"}, plan)


def test_boards_from_before_the_later_options_keep_their_key(reference):
    saved = reference.model_dump()
    assert saved["spec"].pop("compare") == "recipe"
    for name in ("checks", "tie_within", "notes"):
        del saved["spec"][name]
    assert reference.comparability_key == digest(saved)

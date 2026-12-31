"""A model folder can hold its own leaderboard.yaml, and its configs are on it."""

import json
import os

import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib import cli
from machine_learning_lib.backends.planning import board_spec
from machine_learning_lib.config import ConfigError, open_project

SETTINGS = """
templates: configs
profiles:
  local: {backend: local}
models:
  first: {project_name: shop-first}
  second: {project_name: shop-second}
"""
CONFIG = {
    "model_name": "mae",
    "profile": "local",
    "problem": "regression",
    "dataset": {
        "source": {"uri": "rows.parquet", "train": "part == 'train'", "test": "part == 'test'"},
        "key": ["row_id"],
        "features": ["price"],
        "label": {"definition": "units", "dtype": "int"},
    },
    "pipeline": {"estimator": {"name": "linear_regression"}},
    "trainer": {"seed": 1, "strategy": {"optimize": "mae"}},
    "evaluation": {"metrics": [{"name": "mae"}]},
    "tasks": {"train": {"outputs": {"predictions": True}}},
}


def board(name):
    return {"name": name, "version": 1, "reference": "mae", "vary": ["model_name", "trainer.seed"]}


def write(path, **changes):
    """Set keys of a YAML file. A value of None removes the key."""
    data = yaml.safe_load(path.read_text())
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path.write_text(yaml.safe_dump(data))


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.delenv("ML_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    root = tmp_path / "shop"
    (root).mkdir()
    (root / "mlproject.yaml").write_text(SETTINGS)
    for name in ("first", "second"):
        (root / name / "configs").mkdir(parents=True)
        (root / name / "configs/mae.yaml").write_text(yaml.safe_dump(CONFIG))
        (root / name / "leaderboard.yaml").write_text(yaml.safe_dump(board(f"{name}-units")))
        pd.DataFrame(
            {
                "row_id": [f"r{i:02}" for i in range(40)],
                "price": [float(i % 7) for i in range(40)],
                "units": [i % 7 * 2 for i in range(40)],
                "part": ["train"] * 30 + ["test"] * 10,
            }
        ).to_parquet(root / name / "rows.parquet", index=False)
    return root


def membership(folder, model="mae"):
    return open_project(folder).plan(model).leaderboard


def test_every_config_of_the_folder_is_on_its_leaderboard(shop):
    project = open_project(shop / "first")
    assert project.board_file == shop / "first/leaderboard.yaml"
    assert project.board_name() == "first-units"
    found = membership(shop / "first")
    assert (found.name, found.enabled) == ("first-units", True)
    assert project.reference("mae") == "mae"
    assert board_spec(project).name == "first-units"


def test_a_config_that_extends_another_is_on_it_too(shop):
    # A child restates its name and profile. It never inherited the line of a leaderboard.
    child = {"extends": "mae.yaml", "model_name": "seed-2", "profile": "local"}
    child["trainer"] = {"seed": 2}
    (shop / "first/configs/seed-2.yaml").write_text(yaml.safe_dump(child))
    assert membership(shop / "first", "seed-2").name == "first-units"


def test_a_trial_can_stay_out_of_the_ranking(shop):
    write(shop / "first/configs/mae.yaml", leaderboard={"enabled": False})
    found = membership(shop / "first")
    assert (found.name, found.enabled) == ("first-units", False)


def test_a_config_may_still_name_the_board_of_its_folder(shop):
    write(shop / "first/configs/mae.yaml", leaderboard={"name": "first-units"})
    assert membership(shop / "first").name == "first-units"


def test_a_config_cannot_name_another_leaderboard(shop):
    write(shop / "first/configs/mae.yaml", leaderboard={"name": "other"})
    with pytest.raises(ConfigError, match="other.*first-units"):
        membership(shop / "first")


def test_spaces_around_the_name_of_the_file_do_not_matter(shop):
    write(shop / "first/leaderboard.yaml", name=" first-units ")
    project = open_project(shop / "first")
    assert project.board_name() == "first-units"
    assert membership(shop / "first").name == board_spec(project).name == "first-units"


def test_the_folder_file_wins_over_a_shared_one_with_its_name(shop):
    (shop / "leaderboards").mkdir()
    shared = {"name": "first-units", "version": 9, "reference": "mae"}
    (shop / "leaderboards/first-units.yaml").write_text(yaml.safe_dump(shared))
    project = open_project(shop / "first")
    assert board_spec(project).version == 1
    assert board_spec(project, "first-units").version == 1
    with pytest.raises(ValueError, match="first-units"):
        board_spec(project, "other")


def test_a_folder_with_its_own_settings_can_have_the_file(shop):
    (shop / "first/mlproject.yaml").write_text(
        "project_name: alone\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
    )
    assert membership(shop / "first").name == "first-units"


def test_without_the_file_a_config_names_a_shared_one_as_before(shop):
    (shop / "leaderboards").mkdir()
    (shop / "first/leaderboard.yaml").rename(shop / "leaderboards/first-units.yaml")
    project = open_project(shop / "first")
    assert project.board_name() is None
    assert membership(shop / "first") is None
    write(shop / "first/configs/mae.yaml", leaderboard={"name": "first-units"})
    assert membership(shop / "first").name == "first-units"
    assert board_spec(project, "first-units").version == 1
    assert project.reference("mae") == "mae"


def test_without_the_file_only_a_trial_may_leave_the_name_out(shop):
    (shop / "first/leaderboard.yaml").unlink()
    write(shop / "first/configs/mae.yaml", leaderboard={"enabled": False})
    assert membership(shop / "first") is None
    for line in ({}, {"enabled": True}, {"name": None}):
        write(shop / "first/configs/mae.yaml", leaderboard=line)
        with pytest.raises(ConfigError, match="leaderboard.name.*leaderboard.yaml"):
            membership(shop / "first")


def test_a_file_without_a_name_is_named_in_the_error(shop):
    (shop / "first/leaderboard.yaml").write_text("version: 1\nreference: mae\n")
    with pytest.raises(ConfigError, match="leaderboard.yaml"):
        membership(shop / "first")


def ranked(name, folder):
    return [row["run_id"] for row in ml.leaderboard(name, project=folder)["entries"]]


def test_each_folder_ranks_in_its_own_leaderboard(shop):
    first = ml.run("mae", project=shop / "first")
    second = ml.run("mae", project=shop / "second")
    assert first.status == second.status == "completed"
    assert ranked("first-units", shop / "first") == [first.run_id]
    assert ranked("second-units", shop / "second") == [second.run_id]


def test_moving_the_file_to_the_folder_keeps_the_ranking(shop):
    (shop / "leaderboards").mkdir()
    (shop / "first/leaderboard.yaml").rename(shop / "leaderboards/first-units.yaml")
    write(shop / "first/configs/mae.yaml", leaderboard={"name": "first-units"})
    before = ml.run("mae", project=shop / "first")
    (shop / "leaderboards/first-units.yaml").rename(shop / "first/leaderboard.yaml")
    write(shop / "first/configs/mae.yaml", leaderboard=None)
    found = ml.leaderboard("first-units", project=shop / "first")
    assert [row["run_id"] for row in found["entries"]] == [before.run_id]
    assert found["entries"][0]["rank"] == 1
    # A run made after the move joins the same version, next to the one made before.
    child = {"extends": "mae.yaml", "model_name": "seed-2", "profile": "local"}
    child["trainer"] = {"seed": 2}
    (shop / "first/configs/seed-2.yaml").write_text(yaml.safe_dump(child))
    after = ml.run("seed-2", project=shop / "first")
    found = ml.leaderboard(project=shop / "first")
    assert found["version"] == 1
    assert {row["run_id"] for row in found["entries"] if row["rank"]} == {
        before.run_id,
        after.run_id,
    }


def test_the_leaderboard_needs_no_name(shop, capsys):
    run = ml.run("mae", project=shop / "first")
    assert ml.leaderboard(project=shop / "first")["name"] == "first-units"
    assert cli.main(["leaderboard", "--project", str(shop / "first"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"][0]["run_id"] == run.run_id
    named = ml.findings(project=shop / "first", name="first-units")
    assert ml.findings(project=shop / "first") == named
    # Scoring a saved run again opens a folder with the settings alone.
    again = ml.run("mae", project=shop / "first", task="evaluate", source_run_id=run.run_id)
    assert again.metrics == run.metrics
    assert ranked("first-units", shop / "first") == [run.run_id]


def test_another_name_is_refused_in_a_folder_with_the_file(shop):
    with pytest.raises(ValueError, match="first-units"):
        ml.leaderboard("other", project=shop / "first")


def test_without_the_file_the_leaderboard_needs_a_name(shop):
    (shop / "first/leaderboard.yaml").unlink()
    with pytest.raises(ValueError, match="leaderboard.yaml"):
        ml.leaderboard(project=shop / "first")

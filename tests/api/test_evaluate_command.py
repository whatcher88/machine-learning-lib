"""ml evaluate enters a saved package, or one saved model, in the leaderboard of its folder."""

import json
import subprocess
import sys

import pytest

import machine_learning_lib as ml


def command(project, *args):
    return subprocess.run(
        [sys.executable, "-I", "-m", "machine_learning_lib", *args,
         "--project", str(project), "--json"],
        check=False,
        capture_output=True,
        text=True,
        cwd=project.parent,
    )


def cli(project, *args, check=True):
    result = command(project, *args)
    if check:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode == 2
    return json.loads(result.stderr.strip().splitlines()[-1])


def test_the_command_enters_a_package(folders):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    asked = ("evaluate", "c", "--request-id", "once", "--agent", "tester", "--hypothesis", "joined")
    run = cli(final.root, *asked)
    rows, expected = folders.joined()
    assert (run["task"], run["template"], run["status"]) == ("evaluate", "c", "completed")
    assert run["metrics"]["test/rmse"] == pytest.approx(folders.rmse(expected["value"], rows))
    assert [model["name"] for model in run["diagnostics"]["entry"]["models"]] == ["chance", "units"]
    plan = ml.inspect_run(run["run_id"], project=final)["plan"]
    assert (run["request_id"], plan["agent"], plan["hypothesis"]) == ("once", "tester", "joined")
    # The same request ID gives the same run, and no new one.
    assert cli(final.root, *asked)["run_id"] == run["run_id"]
    assert len(ml.list_runs(project=final)) == 1


def test_the_command_scores_on_validation_and_names_one_model(folders):
    final, name = folders.final, f"../example/{folders.units.run_id}"
    run = cli(final.root, "evaluate", name, "--score-on", "validation", "--profile", "local")
    assert set(run["metrics"]) == {"validation/rmse", "validation/bias"}
    assert (run["template"], run["profile"]) == (f"example/{folders.units.run_id}", "local")
    assert run["diagnostics"]["entry"]["kind"] == "model"


def test_the_command_has_no_option_for_data(folders):
    final = folders.final
    for option in ("--inputs", "--source", "--source-run-id", "--segments-file", "--task"):
        result = command(final.root, "evaluate", "c", option, "x")
        assert result.returncode == 2, option
        assert "unrecognized arguments" in result.stderr, option
    result = command(final.root, "evaluate", "c", "--score-on", "train")
    assert result.returncode == 2 and "invalid choice" in result.stderr
    assert ml.list_runs(project=final) == []


def test_an_error_names_what_to_do(folders):
    folders.write_package("d")
    error = cli(folders.final.root, "evaluate", "d", check=False)
    assert error["error"] == "ConfigError"
    assert "is not saved yet. Run ml package d first" in error["message"]

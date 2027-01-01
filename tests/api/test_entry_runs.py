"""A saved package, or one saved model, enters the leaderboard of its folder."""

import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.api.entries import saved_entry
from machine_learning_lib.backends import local
from machine_learning_lib.config import ConfigError


def ranked(project):
    """The runs that have a place in the leaderboard of the folder."""
    rows = ml.leaderboard(project=project)["entries"]
    return [row["run_id"] for row in rows if row["rank"] is not None]


def test_a_package_enters_the_leaderboard(folders):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    run = ml.evaluate("c", project=final)
    assert (run.status, run.task, run.template) == ("completed", "evaluate", "c")
    rows, expected = folders.joined()
    assert run.metrics["test/rmse"] == pytest.approx(folders.rmse(expected["value"], rows))
    assert set(run.metrics) == {"test/rmse", "test/bias"}
    predictions = run.table("predictions")
    assert list(predictions) == ["chance", "units", "value"]
    assert predictions.index.tolist() == sorted(rows.index)
    pd.testing.assert_series_equal(
        predictions["value"], expected["value"].sort_index(), check_names=False, rtol=1e-12
    )
    entry = run.diagnostics["entry"]
    assert (entry["kind"], entry["name"], entry["version"]) == ("package", "c", 1)
    assert [(model["name"], model["run"]) for model in entry["models"]] == [
        ("chance", folders.chance.run_id),
        ("units", folders.units.run_id),
    ]
    assert {model["project"] for model in entry["models"]} == {"example"}
    assert entry["join"] == {"formula": folders.join, "parameters": {}}
    assert run.diagnostics["ranking"]["eligible"] is True
    assert ranked(final) == [run.run_id]
    assert ml.get_run(run.run_id, project=final).metrics == run.metrics
    assert ml.inspect_run(run.run_id, project=final)["plan"]["entry"] == entry


def test_one_model_of_another_folder_enters_directly(folders):
    final, name = folders.final, f"../example/{folders.units.run_id}"
    run = final.evaluate(name)
    assert (run.status, run.task) == ("completed", "evaluate")
    assert run.template == f"example/{folders.units.run_id}"
    rows = folders.rows[folders.rows["part"] == "test"]
    with final.load(name, isolated=True, cache_dir=folders.cache) as model:
        own = model.predict(model.input_schema.select(rows)).fields["value"]
    assert list(run.table("predictions")) == ["value"]
    assert run.metrics["test/rmse"] == pytest.approx(folders.rmse(own, rows))
    entry = run.diagnostics["entry"]
    assert (entry["kind"], entry["name"], entry["join"]) == ("model", run.template, None)
    assert [model["run"] for model in entry["models"]] == [folders.units.run_id]
    assert run.diagnostics["ranking"]["eligible"] is True
    # A name with a slash is shown and opened like any other.
    assert ranked(final) == [run.run_id]
    assert ml.inspect_run(run.run_id, project=final)["plan"]["entry"]["name"] == run.template


def test_a_run_of_the_folder_itself_is_named_with_a_dot(folders):
    final = folders.final
    flat = final.run("flat")
    found = saved_entry(f"./{flat.run_id}", final)
    assert (found.description["kind"], found.description["name"]) == (
        "model",
        f"final/{flat.run_id}",
    )
    assert [model["project"] for model in found.description["models"]] == ["final"]
    assert list(found.archives) == [flat.artifacts["model"].sha256]
    # Without the dot it is one word, which is the name of a package.
    with pytest.raises(ConfigError, match="Expected the name of a saved package"):
        saved_entry(flat.run_id, final)


def test_the_validation_rows_are_scored_and_not_ranked(folders):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    run = ml.evaluate("c", project=final, score_on="validation")
    rows, expected = folders.joined("validation")
    assert set(run.metrics) == {"validation/rmse", "validation/bias"}
    assert run.metrics["validation/rmse"] == pytest.approx(folders.rmse(expected["value"], rows))
    # It asks for no place, so the leaderboard has no entry yet.
    assert "ranking" not in run.diagnostics
    with pytest.raises(KeyError, match="Unknown leaderboard 'forecast'"):
        ml.leaderboard(project=final)
    saved = len(ml.list_runs(project=final))
    with pytest.raises(ConfigError, match="never ranked"):
        ml.evaluate("c", project=final, score_on="validation", log_to_leaderboard=True)
    assert len(ml.list_runs(project=final)) == saved


def test_an_edited_file_is_refused_until_it_is_saved_again(folders):
    final, changed = folders.final, "chance * max(units, 2)"
    final.package("c", cache_dir=folders.cache)
    file = folders.write_package("c", changed)
    with pytest.raises(ConfigError, match="changed since version 1") as caught:
        ml.evaluate("c", project=final)
    assert str(file) in str(caught.value) and "Run ml package c" in str(caught.value)
    assert final.package("c", cache_dir=folders.cache).version == 2
    run = ml.evaluate("c", project=final)
    rows, expected = folders.joined(join=changed)
    assert run.diagnostics["entry"]["version"] == 2
    assert run.metrics["test/rmse"] == pytest.approx(folders.rmse(expected["value"], rows))
    # The saved package stands on its own.
    file.unlink()
    assert ml.evaluate("c", project=final).metrics == run.metrics


def test_a_file_that_is_not_saved_and_an_unknown_name_are_refused(folders):
    final = folders.final
    folders.write_package("d")
    with pytest.raises(ConfigError, match="is not saved yet. Run ml package d first"):
        ml.evaluate("d", project=final)
    address = f"duckdb://results/{folders.units.run_id}/model"
    for name in ("nothing", "exports/model.tar.gz", "s3://example/model.tar.gz", address):
        with pytest.raises(ConfigError, match="Expected the name of a saved package"):
            ml.evaluate(name, project=final)
    with pytest.raises(ConfigError, match="is not a saved model that this project can open"):
        ml.evaluate("../example/train-unknown", project=final)
    assert ml.list_runs(project=final) == []


def test_an_s3_dataset_is_downloaded_before_the_worker_starts(folders, monkeypatch):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    uri = "s3://example/rows.parquet"
    copy = final.root.parent / "downloaded.parquet"
    copy.write_bytes((final.root / "rows.parquet").read_bytes())
    dataset = folders.board["dataset"]
    board = {**folders.board, "dataset": {**dataset, "source": {**dataset["source"], "uri": uri}}}
    (final.root / "leaderboard.yaml").write_text(yaml.safe_dump(board))
    asked = []

    def fetch(address, *, cache_dir):
        asked.append(address)
        return copy

    monkeypatch.setattr(local, "cached_file", fetch)
    run = ml.evaluate("c", project=final)
    rows, expected = folders.joined()
    assert asked == [uri]
    assert run.metrics["test/rmse"] == pytest.approx(folders.rmse(expected["value"], rows))
    plan = ml.inspect_run(run.run_id, project=final)["plan"]
    assert (plan["board_uri"], plan["board"]["uri"]) == (uri, str(copy))

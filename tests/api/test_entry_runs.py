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


def test_the_leaderboard_shows_the_models_and_the_join_of_each_entry(folders):
    final, units = folders.final, folders.units.run_id
    # One segment, so that every entry is also measured on a part of the rows.
    board = {**folders.board, "segments": {"busy": "visits >= 3"}}
    (final.root / "leaderboard.yaml").write_text(yaml.safe_dump(board))
    final.package("c", cache_dir=folders.cache)
    flat = final.run("flat")
    package = ml.evaluate("c", project=final)
    alone = ml.evaluate(f"../example/{units}", project=final)
    entered = (package.run_id, alone.run_id, flat.run_id)

    rows = {row["run_id"]: row for row in ml.leaderboard(project=final)["entries"]}
    assert all(rows[run_id]["rank"] is not None for run_id in entered)
    shown = rows[package.run_id]
    assert [(model["name"], model["project"], model["run"]) for model in shown["models"]] == [
        ("chance", "example", folders.chance.run_id),
        ("units", "example", units),
    ]
    assert shown["models"] == package.diagnostics["entry"]["models"]
    assert shown["join"] == {"formula": folders.join, "parameters": {}}
    one = rows[alone.run_id]
    assert [(model["name"], model["run"]) for model in one["models"]] == [(None, units)]
    assert one["join"] is None
    # A config has no models of its own to show.
    assert (rows[flat.run_id]["models"], rows[flat.run_id]["join"]) == ([], None)
    assert [(rows[run_id]["name"], rows[run_id]["kind"]) for run_id in entered] == [
        ("c", "package"),
        (f"example/{units}", "model"),
        ("flat", "saved forecast"),
    ]

    # The saved predictions of an entry are scored by segment like those of a config.
    by_segment = ml.segments(project=final)
    assert by_segment["not_scored"] == []
    parts = {row["run_id"]: row for row in by_segment["entries"]}
    assert set(parts) == set(entered)
    test, expected = folders.joined()
    busy = test["visits"] >= 3
    assert 0 < busy.sum() < len(test)
    part = parts[package.run_id]["segments"]["busy"]
    assert part["rows"] == busy.sum()
    assert part["value"] == pytest.approx(folders.rmse(expected["value"][busy], test[busy]))
    assert (parts[package.run_id]["name"], parts[package.run_id]["kind"]) == ("c", "package")
    rows = {row["run_id"]: row for row in ml.leaderboard(project=final)["entries"]}
    assert [rows[run_id]["segments"] for run_id in entered] == ["scored"] * 3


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


def test_a_file_that_names_other_models_is_refused(folders):
    final, models = folders.final, folders.models()
    final.package("c", cache_dir=folders.cache)
    path = final.root / "packages/c.yaml"
    as_saved = path.read_text()
    other_run = {"chance": models["chance"], "units": models["chance"]}
    other_order = {"units": models["units"], "chance": models["chance"]}
    for changed in (other_run, other_order):
        path.write_text(yaml.safe_dump({"models": changed, "join": folders.join}, sort_keys=False))
        with pytest.raises(ConfigError, match="changed since version 1"):
            saved_entry("c", final)
    path.write_text(as_saved)
    assert saved_entry("c", final).description["version"] == 1


def test_a_model_named_by_a_file_is_compared_by_its_bytes(folders):
    example = ml.project(folders.final.root.parent / "example")
    (example.root / "packages").mkdir()
    (example.root / "exports").mkdir()
    file = example.export(folders.units.run_id, path=example.root / "exports/units.tar.gz")
    other = example.export(folders.chance.run_id, path=example.root / "exports/other.tar.gz")
    (example.root / "packages/f.yaml").write_text("models:\n  units: exports/units.tar.gz\n")
    example.package("f", cache_dir=folders.cache)
    found = saved_entry("f", example)
    assert [model["run"] for model in found.description["models"]] == [None]
    # The file says the same, and its address now holds another model.
    file.write_bytes(other.read_bytes())
    with pytest.raises(ConfigError, match="changed since version 1") as caught:
        saved_entry("f", example)
    assert "the model 'units'" in str(caught.value) and "is not the saved one" in str(caught.value)
    # An address that cannot be read proves nothing, so it is refused too.
    file.unlink()
    with pytest.raises(ConfigError, match="the model 'units' cannot be read"):
        saved_entry("f", example)
    # Without its file the saved package stands on its own.
    (example.root / "packages/f.yaml").unlink()
    assert saved_entry("f", example).description == found.description


def test_a_model_named_by_an_s3_address_is_compared_the_same_way(folders):
    example = ml.project(folders.final.root.parent / "example")
    (example.root / "packages").mkdir()
    units = example.export(folders.units.run_id, path=example.root / "units.tar.gz").read_bytes()
    chance = example.export(folders.chance.run_id, path=example.root / "other.tar.gz").read_bytes()
    uri, held = "s3://example/models/units/model.tar.gz", {}

    def fetch(address):
        assert address == uri
        return held["now"]

    (example.root / "packages/g.yaml").write_text(f"models:\n  units: {uri}\n")
    held["now"] = units
    example.package("g", cache_dir=folders.cache, read_object=fetch)
    assert saved_entry("g", example, read_object=fetch).description["version"] == 1
    # Another job wrote its model to the same address.
    held["now"] = chance
    with pytest.raises(ConfigError, match="the model 'units' at .* is not the saved one"):
        saved_entry("g", example, read_object=fetch)


def test_a_file_that_is_not_saved_and_an_unknown_name_are_refused(folders):
    final = folders.final
    folders.write_package("d")
    with pytest.raises(ConfigError, match="is not saved yet. Run ml package d first"):
        ml.evaluate("d", project=final)
    address = f"duckdb://results/{folders.units.run_id}/model"
    shown = f"example/{folders.units.run_id}"  # As the leaderboard shows one model.
    for name in ("nothing", "exports/model.tar.gz", "s3://example/model.tar.gz", address, shown):
        with pytest.raises(ConfigError, match="Expected the name of a saved package") as caught:
            ml.evaluate(name, project=final)
        # It says how one model is named.
        assert "../weekly/RUN_ID" in str(caught.value) and "./RUN_ID" in str(caught.value)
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

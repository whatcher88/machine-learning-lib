"""A saved package, or one saved model, enters the leaderboard of its folder."""

import os
from pathlib import Path
from shutil import copytree, ignore_patterns
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.backends import local
from machine_learning_lib.config import ConfigError

EXAMPLE = Path(__file__).parents[1] / "fixtures" / "example"
SETTINGS = "project_name: final\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
JOIN = "chance * max(units, 1)"
# Two rows to train on, four of validation and eight of test, with a made-up answer.
PART = ["train"] * 2 + ["validation"] * 4 + ["test"] * 8
ANSWER = [1.0, 1.0, 0.5, 2.0, 0.0, 1.5, 2.5, 0.0, 1.0, 0.5, 0.0, 1.0, 2.0, 0.5]
SOURCE = {"uri": "rows.parquet", "test": "part == 'test'", "validation": "part == 'validation'"}
LABEL = {"definition": "answer", "dtype": "float"}
BOARD = {
    "name": "forecast",
    "version": 1,
    "reference": "flat",
    "dataset": {"source": SOURCE, "key": ["id"], "label": LABEL},
    "metrics": {"primary": "rmse", "auxiliary": ["bias"]},
}
FLAT = {
    "model_name": "flat",
    "profile": "local",
    "problem": "regression",
    "dataset": {
        "source": {**SOURCE, "train": "part == 'train'"},
        "key": ["id"],
        "features": ["flat"],
        "label": LABEL,
    },
    "pipeline": {"estimator": {"name": "finished_forecast"}},
    "trainer": {"seed": 1},
}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return Path(os.environ.get("ML_TEST_CACHE", tmp_path_factory.mktemp("entry-cache")))


@pytest.fixture(scope="module")
def trained(tmp_path_factory, cache):
    """The example project with its two models, trained once for every test of this file."""
    root = tmp_path_factory.mktemp("trained")
    example = copytree(EXAMPLE, root / "example", ignore=ignore_patterns("__pycache__"))
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ML_PROJECT", raising=False)
        patch.delenv("WANDB_API_KEY", raising=False)
        project = ml.project(example)
        chance = project.run("example.baseline", request_id="chance", cache_dir=cache)
        units = project.run("example.regression", request_id="units", cache_dir=cache)
    return example, chance, units


def write_package(final, name, folders, join=JOIN):
    body = {
        "models": {
            "chance": f"../example/{folders.chance.run_id}",
            "units": f"../example/{folders.units.run_id}",
        },
        "join": join,
    }
    path = final.root / "packages" / f"{name}.yaml"
    path.write_text(yaml.safe_dump(body, sort_keys=False))
    return path


@pytest.fixture
def folders(trained, tmp_path, monkeypatch, cache):
    """Two folders side by side: example, which trained the models, and final, which joins them."""
    monkeypatch.delenv("ML_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    example, chance, units = trained
    copytree(example, tmp_path / "example")
    root = tmp_path / "final"
    (root / "configs").mkdir(parents=True)
    (root / "packages").mkdir()
    (root / "mlproject.yaml").write_text(SETTINGS)
    rows = pd.read_parquet(example / "data/rows.parquet").assign(answer=ANSWER, part=PART, flat=1.0)
    rows.to_parquet(root / "rows.parquet", index=False)
    (root / "leaderboard.yaml").write_text(yaml.safe_dump(BOARD))
    (root / "configs/flat.yaml").write_text(yaml.safe_dump(FLAT))
    found = SimpleNamespace(final=ml.project(root), chance=chance, units=units, cache=cache)
    found.rows = rows.set_index("id")
    write_package(found.final, "c", found)
    return found


def rmse(forecast, rows):
    return float(((forecast - rows["answer"]) ** 2).mean() ** 0.5)


def of_package(folders, part="test", join=JOIN):
    """The rows of one part and what the two models joined give for them, opened directly."""
    rows = folders.rows[folders.rows["part"] == part]
    models = {
        "chance": f"../example/{folders.chance.run_id}",
        "units": f"../example/{folders.units.run_id}",
    }
    with ml.Package(
        models=models, join=join, project=folders.final, cache_dir=folders.cache
    ) as direct:
        return rows, direct.predict(rows).fields


def test_a_package_enters_the_leaderboard(folders):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    run = ml.evaluate("c", project=final)
    assert (run.status, run.task, run.template) == ("completed", "evaluate", "c")
    rows, expected = of_package(folders)
    assert run.metrics["test/rmse"] == pytest.approx(rmse(expected["value"], rows))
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
    assert entry["join"] == {"formula": JOIN, "parameters": {}}
    assert run.diagnostics["ranking"]["eligible"] is True
    assert ml.get_run(run.run_id, project=final).metrics == run.metrics
    assert ml.inspect_run(run.run_id, project=final)["plan"]["entry"] == entry


def test_one_model_of_another_folder_enters_directly(folders):
    final, name = folders.final, f"../example/{folders.units.run_id}"
    run = ml.evaluate(name, project=final)
    assert (run.status, run.task) == ("completed", "evaluate")
    assert run.template == f"example/{folders.units.run_id}"
    rows = folders.rows[folders.rows["part"] == "test"]
    with final.load(name, isolated=True, cache_dir=folders.cache) as model:
        own = model.predict(model.input_schema.select(rows)).fields["value"]
    assert list(run.table("predictions")) == ["value"]
    assert run.metrics["test/rmse"] == pytest.approx(rmse(own, rows))
    entry = run.diagnostics["entry"]
    assert (entry["kind"], entry["name"], entry["join"]) == ("model", run.template, None)
    assert [model["run"] for model in entry["models"]] == [folders.units.run_id]
    assert run.diagnostics["ranking"]["eligible"] is True


def test_the_validation_rows_are_scored_and_not_ranked(folders):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    run = ml.evaluate("c", project=final, score_on="validation")
    rows, expected = of_package(folders, "validation")
    assert set(run.metrics) == {"validation/rmse", "validation/bias"}
    assert run.metrics["validation/rmse"] == pytest.approx(rmse(expected["value"], rows))
    assert "ranking" not in run.diagnostics
    saved = len(ml.list_runs(project=final))
    with pytest.raises(ConfigError, match="never ranked"):
        ml.evaluate("c", project=final, score_on="validation", log_to_leaderboard=True)
    assert len(ml.list_runs(project=final)) == saved


def test_an_edited_file_is_refused_until_it_is_saved_again(folders):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    file = write_package(final, "c", folders, "chance * max(units, 2)")
    with pytest.raises(ConfigError, match="changed since version 1") as caught:
        ml.evaluate("c", project=final)
    assert str(file) in str(caught.value) and "Run ml package c" in str(caught.value)
    assert final.package("c", cache_dir=folders.cache).version == 2
    run = ml.evaluate("c", project=final)
    rows, expected = of_package(folders, join="chance * max(units, 2)")
    assert run.diagnostics["entry"]["version"] == 2
    assert run.metrics["test/rmse"] == pytest.approx(rmse(expected["value"], rows))
    # The saved package stands on its own.
    file.unlink()
    assert ml.evaluate("c", project=final).metrics == run.metrics


def test_a_file_that_is_not_saved_and_an_unknown_name_are_refused(folders):
    final = folders.final
    write_package(final, "d", folders)
    with pytest.raises(ConfigError, match="is not saved yet. Run ml package d first"):
        ml.evaluate("d", project=final)
    for name in ("nothing", "exports/model.tar.gz", "s3://example/model.tar.gz"):
        with pytest.raises(ConfigError, match="Expected the name of a saved package"):
            ml.evaluate(name, project=final)
    assert ml.list_runs(project=final) == []


def test_an_s3_dataset_is_downloaded_before_the_worker_starts(folders, monkeypatch):
    final = folders.final
    final.package("c", cache_dir=folders.cache)
    uri = "s3://example/rows.parquet"
    copy = final.root.parent / "downloaded.parquet"
    copy.write_bytes((final.root / "rows.parquet").read_bytes())
    board = {**BOARD, "dataset": {**BOARD["dataset"], "source": {**SOURCE, "uri": uri}}}
    (final.root / "leaderboard.yaml").write_text(yaml.safe_dump(board))
    asked = []

    def fetch(address, *, cache_dir):
        asked.append(address)
        return copy

    monkeypatch.setattr(local, "cached_file", fetch)
    run = ml.evaluate("c", project=final)
    rows, expected = of_package(folders)
    assert asked == [uri]
    assert run.metrics["test/rmse"] == pytest.approx(rmse(expected["value"], rows))
    plan = ml.inspect_run(run.run_id, project=final)["plan"]
    assert (plan["board_uri"], plan["board"]["uri"]) == (uri, str(copy))

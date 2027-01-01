"""A package file is saved with its models and opened again by its name."""

import os
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.api.locations import result_store
from machine_learning_lib.backends import entries
from machine_learning_lib.config import ConfigError
from machine_learning_lib.runtime.package import Package
from machine_learning_lib.types import PredictionSchema


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return Path(os.environ.get("ML_TEST_CACHE", tmp_path_factory.mktemp("saved-package-cache")))


@pytest.fixture
def local(example_project, monkeypatch, cache):
    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    return ml.project(example_project)


def write(project, name, text):
    folder = project.root / "packages"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.yaml").write_text(text)


def test_a_package_file_is_saved_and_loaded_by_name(local, cache):
    chance = local.run("example.baseline", request_id="chance")
    units = local.run("example.regression", request_id="units")
    write(
        local,
        "c",
        f"models:\n  chance: {chance.model_uri}\n  units: {units.model_uri}\n"
        "join: 'chance*max(units,1)'\n",
    )
    saved = local.package("c", cache_dir=cache)
    assert (saved.name, saved.version, saved.created) == ("c", 1, True)
    assert [model["name"] for model in saved.models] == ["chance", "units"]
    assert [model["run"] for model in saved.models] == [chance.run_id, units.run_id]
    assert [model["sha256"] for model in saved.models] == [
        chance.artifacts["model"].sha256,
        units.artifacts["model"].sha256,
    ]
    assert {model["project"] for model in saved.models} == {"example"}
    assert saved.join == {"formula": "chance * max(units, 1)", "parameters": {}}
    again = ml.package("c", project=local, cache_dir=cache)
    assert (again.version, again.sha256, again.created) == (1, saved.sha256, False)

    rows = pd.read_parquet(local.root / "data/rows.parquet").set_index("id")
    with ml.Package(
        models={"chance": chance.model_uri, "units": units.model_uri},
        join="chance * max(units, 1)",
        project=local,
        cache_dir=cache,
    ) as direct:
        expected = direct.predict(rows).fields
    with local.load("c", isolated=True, cache_dir=cache) as package:
        assert isinstance(package, Package)
        pd.testing.assert_frame_equal(package.predict(rows).fields, expected, check_exact=True)
        opened = list(package.models.values())
    assert len(opened) == 2 and all(model.closed for model in opened)

    # The package opens from its own copies, also when the runs have lost their models.
    with duckdb.connect(str(local.results_path)) as db:
        db.execute(
            "DELETE FROM artifacts WHERE output_key = 'model' AND run_id IN (?, ?)",
            [chance.run_id, units.run_id],
        )
    with pytest.raises(KeyError):
        local.load(units.model_uri, isolated=True, cache_dir=cache)
    with local.load("c", isolated=True, cache_dir=cache) as package:
        pd.testing.assert_frame_equal(package.predict(rows).fields, expected, check_exact=True)


def test_an_edited_file_counts_only_after_it_is_packaged_again(local, cache):
    units = local.run("example.regression", request_id="units")
    rows = pd.read_parquet(local.root / "data/rows.parquet").set_index("id")
    write(local, "d", f"models:\n  units: {units.model_uri}\n")
    assert local.package("d", cache_dir=cache).join == {"formula": "units", "parameters": {}}
    with local.load("d", isolated=True, cache_dir=cache) as package:
        once = package.predict(rows).value

    write(
        local,
        "d",
        f"models:\n  units: {units.model_uri}\n"
        "join:\n  formula: 'units * factor'\n  parameters: {factor: 2}\n",
    )
    with local.load("d", isolated=True, cache_dir=cache) as package:
        pd.testing.assert_series_equal(package.predict(rows).value, once)
    saved = local.package("d", cache_dir=cache)
    assert (saved.version, saved.created) == (2, True)
    assert saved.join == {"formula": "units * factor", "parameters": {"factor": 2.0}}
    with local.load("d", isolated=True, cache_dir=cache) as package:
        pd.testing.assert_series_equal(package.predict(rows).value, once * 2)

    # Only a plain name is read as a package, also when something is saved under another one.
    _, document, archives = result_store(local).read_package("d")
    result_store(local).save_package("d.tar.gz", document, archives)
    # A file ending means a file. A folder or a scheme means a run, and there is no run d.
    with pytest.raises(OSError):
        local.load("d.tar.gz", isolated=True, cache_dir=cache)
    for run in ("./d", "duckdb://results/d/model"):
        with pytest.raises(KeyError, match="Unknown run 'd'"):
            local.load(run, isolated=True, cache_dir=cache)


def test_a_package_that_cannot_open_is_not_saved(local, cache):
    units = local.run("example.regression", request_id="units")
    store = result_store(local)
    write(local, "typo", f"models:\n  units: {units.model_uri}\njoin: 'unit * 2'\n")
    with pytest.raises(ValueError, match="unit"):
        local.package("typo", cache_dir=cache)
    write(local, "gone", "models:\n  units: duckdb://results/no-such-run/model\n")
    with pytest.raises((KeyError, ValueError), match="no-such-run"):
        local.package("gone", cache_dir=cache)
    with pytest.raises(ConfigError, match="missing.yaml"):
        local.package("missing", cache_dir=cache)
    assert not any(store.has_package(name) for name in ("typo", "gone", "missing"))


def test_every_model_is_opened_before_the_package_is_saved(local, cache, monkeypatch):
    units = local.run("example.regression", request_id="units")
    write(local, "d", f"models:\n  units: {units.model_uri}\n")
    opened = []

    class OnAnotherScale:
        """A model that opens, and that a package then refuses."""

        output_schema = PredictionSchema("regression", ("value",), scale="log")
        closed = False

        def close(self):
            self.closed = True

    def open_it(archive, **options):
        opened.append(OnAnotherScale())
        return opened[-1]

    monkeypatch.setattr(entries, "load_verified", open_it)
    with pytest.raises(ValueError, match="scale"):
        local.package("d", cache_dir=cache)
    assert not result_store(local).has_package("d")
    assert [model.closed for model in opened] == [True]


def test_an_error_names_the_file_and_the_model(local, cache):
    write(local, "bare", "models:\n  units: train-0123abcd\n")
    with pytest.raises(ConfigError, match="bare.yaml(.|\n)*'units'(.|\n)*train-0123abcd"):
        local.package("bare", cache_dir=cache)
    write(
        local,
        "nan",
        "models:\n  units: x\njoin:\n  formula: 'units * k'\n  parameters: {k: .nan}\n",
    )
    with pytest.raises(ConfigError, match="nan.yaml(.|\n)*'k'"):
        local.package("nan", cache_dir=cache)

"""A package file is saved with its models and opened again by its name."""

import os
from pathlib import Path

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.api.locations import result_store
from machine_learning_lib.config import ConfigError
from machine_learning_lib.runtime.package import Package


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

    # Only a plain name is read as a package.
    for other in ("./d", "d.tar.gz", "duckdb://results/d/model"):
        with pytest.raises((KeyError, OSError, ValueError)):
            local.load(other, isolated=True, cache_dir=cache)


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

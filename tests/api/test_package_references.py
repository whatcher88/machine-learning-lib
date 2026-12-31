"""A package opens saved models by reference, each in its own process, and closes them."""

import os
from pathlib import Path

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.api import results


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return Path(os.environ.get("ML_TEST_CACHE", tmp_path_factory.mktemp("package-ml-cache")))


@pytest.fixture
def local(example_project, monkeypatch, cache):
    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    return ml.project(example_project)


@pytest.fixture
def opened(monkeypatch):
    """Every model that load opens during the test."""
    seen = []
    load = results.load

    def remember(*args, **kwargs):
        seen.append(load(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(results, "load", remember)
    return seen


def test_saved_models_by_reference(local, cache, opened):
    chance = local.run("example.baseline", request_id="chance")
    units = local.run("example.regression", request_id="units")
    rows = pd.read_parquet(local.root / "data/rows.parquet").set_index("id")
    with local.load(chance.model_uri, isolated=True) as one:
        probability = one.predict(rows[["visits", "price"]]).probability
    with local.load(units.model_uri, isolated=True) as two:
        value = two.predict(rows[["visits", "price"]]).value

    with ml.Package(
        models={"chance": chance.model_uri, "units": units.model_uri},
        join="chance * max(units, 1)",
        project=local,
        cache_dir=cache,
    ) as package:
        out = package.predict(rows)
        assert package.inputs == ("visits", "price")
        assert [model.closed for model in package.models.values()] == [False, False]
    assert list(out.fields) == ["chance", "units", "value"]
    pd.testing.assert_series_equal(out.value, probability * value.clip(lower=1), check_names=False)
    assert len(opened) == 2 and all(model.closed for model in opened)


def test_given_models_stay_open_and_a_failed_package_closes_what_it_opened(local, cache, opened):
    units = local.run("example.regression", request_id="units")
    with local.load(units.model_uri, isolated=True) as given:
        with ml.Package(models={"units": given}):
            pass
        assert not given.closed
    # A wrong formula is found before any model is opened.
    with pytest.raises(ValueError, match="missing_model"):
        ml.Package(
            models={"units": units.model_uri},
            join="units * missing_model",
            project=local,
            cache_dir=cache,
        )
    assert opened == []
    with pytest.raises((KeyError, ValueError), match="no-such-run"):
        ml.Package(
            models={"units": units.model_uri, "other": "duckdb://results/no-such-run/model"},
            join="units + other",
            project=local,
            cache_dir=cache,
        )
    assert len(opened) == 1 and opened[0].closed

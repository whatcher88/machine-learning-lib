"""Reader parity, project extensions, projection and fit/scoring boundaries."""

import sys
from dataclasses import replace
from hashlib import sha256

import duckdb
import pandas as pd
import pytest

from machine_learning_lib import register
from machine_learning_lib.data import load_dataset
from machine_learning_lib.registry import Registry


@pytest.fixture
def spec(example_request):
    return example_request.dataset


def assert_matches(expected, actual):
    assert expected.manifest == actual.manifest
    assert expected.membership_digest == actual.membership_digest
    for role, batch in expected.batches.items():
        other = actual.batches[role]
        pd.testing.assert_frame_equal(batch.X, other.X)
        pd.testing.assert_series_equal(batch.y, other.y)
        pd.testing.assert_frame_equal(batch.context, other.context)


def test_frame_duckdb_and_partition_directory_match_parquet(spec, tmp_path):
    original = load_dataset(spec)
    assert original.snapshot_digest == sha256(spec.uri.read_bytes()).hexdigest()
    frame = pd.read_parquet(spec.uri).sample(frac=1.0, random_state=3)
    before = frame.copy()
    as_frame = load_dataset(replace(spec, source="frame"), frame=frame)
    assert_matches(original, as_frame)
    pd.testing.assert_frame_equal(frame, before)

    partitioned = tmp_path / "segments"
    frame.assign(branch=["north", "south"] * 7).to_parquet(
        partitioned, index=False, partition_cols=["branch"]
    )
    directory_spec = replace(spec, uri=partitioned)
    assert_matches(original, load_dataset(directory_spec))
    filtered = load_dataset(
        replace(directory_spec, filters=("branch == 'north' or branch == 'south'",))
    )
    assert original.membership_digest == filtered.membership_digest

    warehouse = tmp_path / "input.duckdb"
    with duckdb.connect(str(warehouse)) as db:
        db.register("raw", frame)
        db.execute("CREATE SCHEMA analytics")
        db.execute("CREATE TABLE analytics.sales AS FROM raw")
        db.execute("CREATE VIEW analytics.approved AS FROM analytics.sales")
    old = warehouse.read_bytes()
    db_spec = replace(
        spec,
        source="duckdb",
        uri=warehouse,
        source_parameters={
            "database": "input.duckdb",
            "relation": "analytics.sales",
            "read_only": True,
        },
    )
    result = load_dataset(db_spec)
    assert_matches(original, result)
    view = load_dataset(replace(db_spec, source_parameters={"relation": "analytics.approved"}))
    assert_matches(original, view)
    assert view.snapshot_digest != result.snapshot_digest
    assert warehouse.read_bytes() == old


def test_read_only_relation_and_missing_sources(spec, tmp_path):
    warehouse = tmp_path / "warehouse.duckdb"
    db_spec = replace(spec, source="duckdb", uri=warehouse)
    with pytest.raises(FileNotFoundError):
        load_dataset(replace(db_spec, source_parameters={"relation": "missing"}))
    assert not warehouse.exists()
    with duckdb.connect(str(warehouse)) as db:
        db.execute("CREATE TABLE demo AS SELECT 1")
    for params in (
        {"relation": "demo", "read_only": False},
        {"relation": "demo; DROP TABLE demo"},
        {},
    ):
        with pytest.raises(ValueError, match="relation|read_only"):
            load_dataset(replace(db_spec, source_parameters=params))
    with pytest.raises(ValueError, match="frame"):
        load_dataset(replace(spec, source="frame"))
    with pytest.raises(FileNotFoundError):
        load_dataset(replace(spec, uri=tmp_path / "absent"))


def test_project_reader_works_without_discovering_legacy_processors(spec, tmp_path, monkeypatch):
    package = tmp_path / "consumer"
    package.mkdir()
    (package / "__init__.py").write_text("")
    for kind in ("processors", "sources"):
        (package / kind).mkdir()
    (package / "sources/__init__.py").write_text("""
from machine_learning_lib import DatasetSource, register
import pandas as pd

@register.source("history")
class History(DatasetSource):
    def read(self, spec):
        assert spec.parameters["version"] == "2026"
        return pd.read_parquet(spec.uri)
""")
    (package / "processors/__init__.py").write_text("raise AssertionError('old processor')")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = Registry("consumer")
    source = replace(
        spec,
        source="history",
        source_parameters={"version": "2026"},
        filters=("visits > 1",),
    )
    try:
        assert not hasattr(register, "processor")
        assert all(entry.kind != "processor" for entry in registry.components())
        assert_matches(load_dataset(replace(spec, filters=source.filters)),
                       load_dataset(source, registry=registry))
    finally:
        for name in tuple(sys.modules):
            if name.split(".")[0] == "consumer":
                sys.modules.pop(name)


def test_scoring_filters_and_weights_are_independent(spec):
    frame = pd.read_parquet(spec.uri)
    frame["weight"] = 1.5
    frame["score_weight"] = 2.0
    frame["eligible"] = frame.visits >= 3
    weighted = replace(
        spec,
        source="frame",
        weight_column="weight",
        eval_filters=("eligible == True", "price < 5"),
    )
    fitted = load_dataset(weighted, frame=frame)
    assert len(fitted.training_data().train.X) == 5
    assert fitted.training_data().train.sample_weight.eq(1.5).all()
    assert fitted.scoring_data("test").sample_weight is None
    with_scores = load_dataset(replace(weighted, scoring_weight_column="score_weight"), frame=frame)
    assert with_scores.training_data().validation.keys.tolist() == ["r07", "r09"]
    assert with_scores.scoring_data("test").keys.tolist() == ["r12", "r13", "r14"]
    assert with_scores.scoring_data("test").sample_weight.eq(2).all()
    assert tuple(with_scores.scoring_data("test").X) == spec.features
    assert with_scores.manifest.partitions["test"] == ("r11", "r12", "r13", "r14")
    with pytest.raises(ValueError, match="weight"):
        load_dataset(
            replace(weighted, scoring_weight_column="score_weight"),
            frame=frame.assign(score_weight=-1),
        )
    with pytest.raises(ValueError, match="outcome"):
        load_dataset(replace(weighted, scoring_weight_column="visits"), frame=frame)


def test_test_only_source_keeps_identical_scoring_identity(example_project, monkeypatch):
    from machine_learning_lib.config import open_project

    monkeypatch.syspath_prepend(str(example_project / "src"))
    before = set(sys.modules)
    try:
        plan = open_project(example_project).plan("example.baseline")
        spec = plan.request.dataset
        full = load_dataset(spec)
        test = full.scoring_data("test")
        frame = pd.read_parquet(spec.uri)
        frame.loc[frame.id.isin(test.keys)].to_parquet(spec.uri, index=False)
        reduced = load_dataset(spec, score_only="test")
        original = plan.execution_plan(full, package_digest="wheel")["fingerprints"]
        scored = plan.execution_plan(reduced, package_digest="wheel")["fingerprints"]
        assert original["membership"] != scored["membership"]
        assert original["scoring"] == scored["scoring"]
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] == "example_ml":
                del sys.modules[name]

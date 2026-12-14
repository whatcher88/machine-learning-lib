"""Local release approval and A/B/A rollback, with no project results database."""

import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.artifacts import ArchiveWriter, build_wheel
from machine_learning_lib.pipeline import archive_metadata, build_pipeline
from machine_learning_lib.releases import (
    PredictionFixture,
    ReleaseService,
    ReleaseStore,
    RuntimeImage,
)
from machine_learning_lib.runtime import environment_lock
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec


def approval(release_id, data, image):
    return {
        "schema_version": 1,
        "release_id": release_id,
        "run_id": f"train-{release_id}",
        "model": {"uri": f"models/{release_id}.tar.gz", "sha256": sha256(data).hexdigest()},
        "runtime_image": image.reference,
    }


def test_create_only_manifest_and_pinned_images(tmp_path):
    store = ReleaseStore(tmp_path)
    image = RuntimeImage.for_lock("local/inference", b"lock")
    manifest = approval("A", b"model", image)
    for change in (
        {"runtime_image": "local/inference:latest"},
        {"runtime_image": "local/inference:latest@sha256:" + "a" * 64},
        {"schema_version": 2},
        {"model": {"uri": "/models/example", "sha256": "missing"}},
        {"unexpected": 3},
        {"release_id": "../other"},
    ):
        with pytest.raises(ValueError):
            store.approve({**manifest, **change})
    with pytest.raises(KeyError):
        store.get("A")
    assert store.approve(manifest) == "A"
    assert store.approve(manifest) == "A"
    with pytest.raises(ValueError, match="immutable"):
        store.approve(approval("A", b"changed", image))
    assert ReleaseStore(tmp_path).get("A").model.sha256 == sha256(b"model").hexdigest()


def test_promote_failed_candidates_then_rollback(
    example_project,
    example_request,
    example_batches,
    tmp_path,
    monkeypatch,
):
    import sys

    store = ReleaseStore(tmp_path / "trusted")
    wheel = build_wheel(example_project, "example_ml", cache_dir=tmp_path / "build")
    lock = environment_lock(wheel)
    image_a = RuntimeImage.for_lock("local/ml-inference", lock, build_id="A")
    image_b = RuntimeImage.for_lock("local/ml-inference", lock, build_id="B")
    assert image_a.reference != image_b.reference
    incoming = tmp_path / wheel.filename
    incoming.write_bytes(wheel.data)
    train, test = example_batches["train"], example_batches["test"]
    fixtures = {}
    files = store.root / "models"
    files.mkdir(parents=True)
    with monkeypatch.context() as patch:
        patch.syspath_prepend(str(incoming))
        from example_ml.postprocessors import ExpectedUnits

        try:
            for key, factor, image in (("A", 2.0, image_a), ("B", 3.0, image_b)):
                recipe = replace(
                    example_request.pipeline,
                    postprocessors=(ComponentSpec("expected_units", {"units_per_sale": factor}),),
                )
                model = build_pipeline(recipe, postprocessors={"expected_units": ExpectedUnits})
                Trainer(example_request.trainer).fit_in_place(model, train)
                writer = ArchiveWriter()
                model.save(writer)
                data = writer.finish(
                    components_package="example_ml",
                    wheel=wheel,
                    environment_lock=lock,
                    **archive_metadata(model),
                )
                (files / f"{key}.tar.gz").write_bytes(data)
                store.approve(approval(key, data, image))
                fixtures[key] = PredictionFixture(
                    f"fixture-{key}",
                    test,
                    model.predict(test.X),
                    model.output_schema,
                )
        finally:
            for name in list(sys.modules):
                if name.split(".")[0] == "example_ml":
                    sys.modules.pop(name)

    loaded = []
    real_load = ml.load

    def record(*args, **kwargs):
        loaded.append(real_load(*args, **kwargs))
        return loaded[-1]

    monkeypatch.setattr(ml, "load", record)
    monkeypatch.chdir(tmp_path)
    example_project.rename(tmp_path / "offline")
    cache = Path(os.environ.get("ML_TEST_CACHE", tmp_path / "cache"))
    with ReleaseService(store, cache_dir=cache) as service:
        fixture = fixtures["B"]
        with pytest.raises(RuntimeError, match="active"):
            service.predict(test.X)
        service.deploy("A", image=image_a, fixture=fixtures["A"])

        path = files / "B.tar.gz"
        original = path.read_bytes()
        path.write_bytes(original + b"changed")
        with pytest.raises(ValueError, match="SHA-256"):
            service.deploy("B", image=image_b, fixture=fixture)
        path.write_bytes(original)
        with pytest.raises(ValueError, match="image"):
            service.deploy("B", image=image_a, fixture=fixture)
        wrong = RuntimeImage.for_lock("local/ml-inference", b"other runtime")
        store.approve({**approval("B", original, wrong), "release_id": "wrong-lock"})
        with pytest.raises(ValueError, match="lock"):
            service.deploy("wrong-lock", image=wrong, fixture=fixture)
        assert len(loaded) == 1
        with pytest.raises(ValueError, match="prediction"):
            service.deploy("B", image=image_b, fixture=fixtures["A"])
        assert service.active_release_id == "A"
        assert loaded[-1].closed and not loaded[0].closed
        pd.testing.assert_frame_equal(service.predict(test.X).fields, fixtures["A"].expected.fields)
        service.deploy("B", image=image_b, fixture=fixture)
        assert service.active_release_id == "B"
        assert loaded[0].closed
        pd.testing.assert_frame_equal(service.predict(test.X).fields, fixture.expected.fields)
        service.deploy("A", image=image_a, fixture=fixtures["A"])
        pd.testing.assert_frame_equal(service.predict(test.X).fields, fixtures["A"].expected.fields)
        assert service.active_release_id == "A"
        assert len(loaded) == 4
    assert all(p.closed for p in loaded)
    assert not list(tmp_path.rglob("*.duckdb"))
    assert "example_ml" not in sys.modules
    assert [r["result"] for r in store.verifications("A")] == ["passed", "passed"]
    receipts = store.verifications("B")
    assert [r["result"] for r in receipts] == ["failed", "failed", "failed", "passed"]
    assert receipts[-1]["fixture_version"] == fixture.version
    assert receipts[-1]["tolerance"] == fixture.tolerance
    assert receipts[-1]["max_absolute_error"] == pytest.approx(0.0)


def test_frozen_batch_checks_output_schema_class_order_and_tolerance(example_batches):
    from machine_learning_lib.types import Predictions, PredictionSchema

    class Predictor:
        def predict(self, X, *, context):
            return self.values

    batch = example_batches["test"]
    matrix = pd.DataFrame(
        [[0.2, 0.3, 0.5]] * len(batch.keys), index=batch.keys, columns=["z", "a", "t"]
    )
    expected = Predictions(pd.DataFrame(index=batch.keys), matrix)
    schema = PredictionSchema("multiclass", ("probabilities",), ("z", "a", "t"))
    fixture = PredictionFixture("v1", batch, expected, schema, tolerance=1e-6)
    predictor = Predictor()
    predictor.output_schema = replace(schema, classes=("a", "t", "z"))
    with pytest.raises(ValueError, match="schema"):
        fixture.check(predictor, {})
    predictor.output_schema = schema
    predictor.values = Predictions(expected.fields, matrix.iloc[:, ::-1])
    with pytest.raises(ValueError, match="class order"):
        fixture.check(predictor, {})
    predictor.values = Predictions(expected.fields.iloc[::-1], matrix.iloc[::-1])
    with pytest.raises(ValueError, match="keys"):
        fixture.check(predictor, {})
    predictor.values = Predictions(expected.fields, matrix + 1e-8)
    fixture.check(predictor, {})
    predictor.values = Predictions(expected.fields, matrix + 1e-5)
    with pytest.raises(ValueError, match="prediction"):
        fixture.check(predictor, {})

"""Exercise the Phase 1 modules together before storage and worker provisioning."""

import json
import sys
from datetime import date
from hashlib import sha256
from importlib.metadata import version
from platform import python_version

import pandas as pd
import pytest

from machine_learning_lib.artifacts import ArchiveWriter, build_wheel, verify_archive
from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.training import Trainer


@pytest.fixture
def packaged_project(example_project, tmp_path, monkeypatch):
    project = open_project(example_project)
    wheel = build_wheel(project.root, project.registry.package, cache_dir=tmp_path / "cache")
    # The pure-Python fixture can be imported directly from its training wheel.
    path = tmp_path / wheel.filename
    path.write_bytes(wheel.data)
    monkeypatch.syspath_prepend(str(path))
    before = set(sys.modules)
    try:
        yield project, wheel
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] == wheel.package:
                sys.modules.pop(name, None)


def test_resolve_fit_and_restore(packaged_project, example_expected):
    project, consumer_wheel = packaged_project
    request = project.resolve("example.baseline")
    dataset = load_dataset(request.dataset, outcomes_through=date(2026, 1, 15))
    assert dataset.manifest.partitions == {
        split: tuple(keys) for split, keys in example_expected["partitions"].items()
    }
    assert dataset.manifest.excluded == tuple(example_expected["excluded"])
    assert not project.results_path.exists()

    (step,) = request.pipeline.postprocessors
    entry = project.registry.lookup("postprocessor", step.name)
    catalog = {entry.name: entry.symbol}
    model = build_pipeline(request.pipeline, postprocessors=catalog)
    Trainer(request.trainer).fit(model, dataset.training_data().train)
    test = dataset.scoring_data(request.options.score_on)
    predictions = model.predict_all(test.X, context=test.inference_context)
    (metric,) = request.evaluation
    evaluator = project.registry.lookup("evaluation", metric.name).create(**metric.parameters)
    report = evaluator.evaluate(test, predictions)
    expected = (test.context["units"] - 2 * predictions.probability).abs().mean()
    assert report.scalars[request.trainer.optimize] == pytest.approx(expected)

    writer = ArchiveWriter()
    model.save(writer)
    # A synthetic pin exercises the archive format without provisioning a runtime.
    lock = {
        "python": python_version(), "platform": sys.platform,
        "packages": {
            "machine-learning-lib": {"version": version("machine-learning-lib"), "sha256": "a" * 64},
        },
    }
    archive = writer.finish(
        components_package=request.components_package, wheel=consumer_wheel,
        codec="binary", codec_version=1, environment_lock=json.dumps(lock).encode(),
        schema={"names": request.dataset.features, "positive_class": 1},
        components=[{
            "kind": entry.kind, "name": entry.name,
            "module": entry.symbol.__module__, "qualname": entry.symbol.__qualname__,
        }],
    )
    verified = verify_archive(archive, trusted_sha256=sha256(archive).hexdigest())
    assert verified.read_bytes(consumer_wheel.path) == consumer_wheel.data
    restored = load_pipeline(verified, postprocessors=catalog)
    replay = restored.predict_all(test.X, context=test.inference_context)
    pd.testing.assert_frame_equal(replay.fields, predictions.fields, check_exact=True)

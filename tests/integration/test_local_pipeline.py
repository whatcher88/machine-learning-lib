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
from machine_learning_lib.pipeline import archive_metadata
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


@pytest.mark.parametrize(
    "template, problem",
    [
        ("example.baseline", "binary"),
        ("example.regression", "regression"),
    ],
)
def test_resolve_fit_and_restore(packaged_project, example_expected, template, problem):
    project, consumer_wheel = packaged_project
    request = project.resolve(template)
    assert request.problem == problem
    if problem == "regression":
        rows = pd.read_parquet(request.dataset.uri)
        rows["units"] = rows["units"] / 2.0
        rows.to_parquet(request.dataset.uri, index=False)
    dataset = load_dataset(request.dataset, outcomes_through=date(2026, 1, 15))
    assert dataset.manifest.partitions == {
        split: tuple(keys) for split, keys in example_expected["partitions"].items()
    }
    assert dataset.manifest.excluded == tuple(example_expected["excluded"])
    assert not project.results_path.exists()

    model = project.build_pipeline(request)
    Trainer(request.trainer).fit_in_place(model, dataset.training_data().train)
    test = dataset.scoring_data(request.options.score_on)
    predictions = model.predict(test.X, context=test.inference_context)
    if problem == "regression":
        assert test.y.tolist() == [0.0, 0.5, 1.5, 0.5]
        assert list(predictions.fields) == ["value"]
    else:
        assert predictions.value.equals(2 * predictions.probability)
    (metric,) = request.evaluation
    evaluator = project.registry.lookup("evaluation", metric.name).create(**metric.parameters)
    report = evaluator.evaluate(test, predictions)
    expected = (test.context["units"] - predictions.value).abs().mean()
    assert report.scalars[request.trainer.optimize] == pytest.approx(expected)

    writer = ArchiveWriter()
    model.save(writer)
    # A synthetic pin exercises the archive format without provisioning a runtime.
    lock = {
        "python": python_version(),
        "platform": sys.platform,
        "packages": {
            "machine-learning-lib": {
                "version": version("machine-learning-lib"),
                "sha256": "a" * 64,
            },
        },
    }
    archive = writer.finish(
        components_package=request.components_package,
        wheel=consumer_wheel,
        environment_lock=json.dumps(lock).encode(),
        **archive_metadata(model),
    )
    verified = verify_archive(archive, trusted_sha256=sha256(archive).hexdigest())
    assert verified.read_bytes(consumer_wheel.path) == consumer_wheel.data
    restored = project.load_pipeline(verified)
    assert restored.problem == problem
    replay = restored.predict(test.X, context=test.inference_context)
    pd.testing.assert_frame_equal(replay.fields, predictions.fields, check_exact=True)
    for change in ({"codec": "other"}, {"codec_version": 987}, {"schema": {"names": ["bogus"]}}):
        wrong = writer.finish(
            components_package=request.components_package,
            wheel=consumer_wheel,
            environment_lock=json.dumps(lock).encode(),
            **(archive_metadata(model) | change),
        )
        with pytest.raises(ValueError, match="codec|schema"):
            project.load_pipeline(verify_archive(wrong, trusted_sha256=sha256(wrong).hexdigest()))

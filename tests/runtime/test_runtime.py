"""Offline runtime contract, with real consumer wheels and process boundaries."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from shutil import copytree, ignore_patterns, rmtree

import pandas as pd
import pytest

from machine_learning_lib.artifacts import ArchiveWriter, build_wheel, verify_archive
from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.pipeline import archive_metadata, build_pipeline
from machine_learning_lib.runtime import (
    assert_runtime,
    environment,
    environment_lock,
    load_verified,
    prepare_environment,
)
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import PipelineSpec


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("runtime")


def bundle(model, lock, wheel=None):
    writer = ArchiveWriter()
    model.save(writer)
    raw = writer.finish(
        components_package=wheel.package if wheel else None,
        wheel=wheel,
        environment_lock=lock,
        **archive_metadata(model),
    )
    return verify_archive(raw, trusted_sha256=sha256(raw).hexdigest())


@pytest.fixture(scope="module")
def fixture(cache, tmp_path_factory):
    source = Path(__file__).parents[1] / "fixtures/example"
    root = tmp_path_factory.mktemp("source")
    project = open_project(
        copytree(source, root / "example", ignore=ignore_patterns("__pycache__"))
    )
    wheel = build_wheel(project.root, "example_ml", cache_dir=root / "builds")
    lock = environment_lock(wheel)
    path = root / wheel.filename
    path.write_bytes(wheel.data)
    previous = set(sys.modules)
    sys.path.insert(0, str(path))
    try:
        request = project.resolve("example.baseline")
        dataset = load_dataset(request.dataset)
        model = project.build_pipeline(request)
        Trainer(request.trainer).fit_in_place(model, dataset.training_data().train)
        archive = bundle(model, lock, wheel)
        X = dataset.scoring_data("test").X
        expected = model.predict(X).fields
    finally:
        sys.path.remove(str(path))
        for name in set(sys.modules) - previous:
            if name.split(".")[0] == wheel.package:
                sys.modules.pop(name, None)
    evaluator = project.root / "src/example_ml/evaluators/units.py"
    with evaluator.open("a", encoding="utf-8") as stream:
        stream.write("\n# Evaluation-only change\n")
    evaluator_only = build_wheel(project.root, "example_ml", cache_dir=root / "builds")
    # Deliberately change prediction behavior without changing the version or class names.
    component = project.root / "src/example_ml/postprocessors/units.py"
    component.write_text(
        component.read_text().replace("* self.units_per_sale", "* self.units_per_sale * 3")
    )
    other = build_wheel(project.root, "example_ml", cache_dir=root / "builds")
    assert other.version == wheel.version and other.sha256 != wheel.sha256
    changed = bundle(model, lock, other)
    rmtree(root)  # The checkout, original wheel, and build cache are gone before any load.
    return archive, changed, wheel, lock, X, expected, evaluator_only


def test_in_process_requires_real_installed_wheel(fixture, cache, monkeypatch):
    archive, _, wheel, lock, X, expected, _ = fixture
    original = list(sys.path)
    with pytest.raises(ValueError, match="example.*isolated=True"):
        load_verified(archive, cache_dir=cache)
    assert sys.path == original
    with pytest.raises(TypeError, match="verified"):
        load_verified(archive.data, isolated=True, cache_dir=cache)
    original_prepare = environment._prepare
    calls = []

    def count(*args):
        calls.append(True)
        original_prepare(*args)

    monkeypatch.setattr(environment, "_prepare", count)
    # Same semantic pins, independently versioned lock file and cache key.
    alternate_lock = json.dumps(json.loads(lock), indent=2).encode()
    with ThreadPoolExecutor(max_workers=2) as pool:
        interpreters = list(
            pool.map(
                lambda _: prepare_environment(alternate_lock, wheel, cache_dir=cache), range(2)
            )
        )
    assert interpreters[0] == interpreters[1]
    assert len(calls) == 1
    assert prepare_environment(lock, wheel, cache_dir=cache) != interpreters[0]
    assert Path(sys.prefix).resolve() != interpreters[0].parent.parent
    test_archive = cache / "offline.tar.gz"
    test_archive.write_bytes(archive.data)
    result = subprocess.run(
        [
            str(interpreters[0]),
            "-I",
            "-B",
            "-c",
            """
import json, sys
from pathlib import Path
import pandas as pd
from machine_learning_lib.artifacts import verify_archive
from machine_learning_lib.runtime import load_verified

obj = verify_archive(Path("offline.tar.gz").read_bytes(), trusted_sha256=sys.argv[1])
with load_verified(obj) as loaded:
    X = pd.DataFrame(**json.load(sys.stdin))
    print(json.dumps(loaded.predict(X).fields.to_dict("split")))
assert "example_ml.evaluators" not in sys.modules
assert loaded.closed
""",
            archive.sha256,
        ],
        input=json.dumps(X.to_dict("split")),
        cwd=cache,
        check=True,
        text=True,
        capture_output=True,
    )
    frame = pd.DataFrame(**json.loads(result.stdout))
    frame.index.name = expected.index.name
    pd.testing.assert_frame_equal(frame, expected, check_exact=True)


def test_concurrent_isolation_and_cleanup(fixture, cache):
    archive, changed, _, _, X, expected, _ = fixture
    with load_verified(archive, isolated=True, cache_dir=cache) as first:
        with load_verified(archive, isolated=True, cache_dir=cache) as second:
            assert first.interpreter == second.interpreter
            assert first._process.pid != second._process.pid
            assert first.input_schema == second.input_schema
            assert first.output_schema == second.output_schema
            # Only the model's own columns are sent to the worker.
            wider = X.assign(units=object()).iloc[:, ::-1]
            pd.testing.assert_frame_equal(first.predict(wider).fields, expected, check_exact=True)
            with pytest.raises(ValueError, match="Missing features.*price"):
                first.predict(wider.drop(columns="price"))
            pd.testing.assert_frame_equal(first.predict_all(X).fields, expected, check_exact=True)
        assert second.closed and second._process.poll() == 0
        assert not Path(second._work.name).exists()
        with load_verified(changed, isolated=True, cache_dir=cache) as other:
            assert first.interpreter != other.interpreter
            pd.testing.assert_series_equal(other.predict(X).value, 3 * expected.value)
            pd.testing.assert_series_equal(first.predict_proba(X), expected.probability)
        first._process.kill()
        first._process.wait()
        with pytest.raises(RuntimeError, match="worker exited"):
            first.predict(X)
    assert first.closed and not Path(first._work.name).exists()
    first.close()
    with pytest.raises(RuntimeError, match="closed"):
        first.predict(X)


def test_built_in_and_interrupted_provisioning(
    cache, example_request, example_batches, monkeypatch
):
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    X = example_batches["test"].X
    lock = environment_lock()
    archive = bundle(model, lock)
    with load_verified(archive) as local:
        expected = local.predict(X)
    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    previous = (
        set((cache / "environments").glob("*")) if (cache / "environments").exists() else set()
    )

    def interrupted(staging, *_):
        (staging / "incomplete").touch()
        raise OSError("installation interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(environment, "_prepare", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            load_verified(archive, isolated=True)
    assert not list(cache.rglob("incomplete"))
    assert not any(p.is_dir() and p not in previous for p in (cache / "environments").iterdir())
    with load_verified(archive, isolated=True) as isolated:
        pd.testing.assert_frame_equal(isolated.predict(X).fields, expected.fields, check_exact=True)
        assert isolated.input_schema == local.input_schema
        assert isolated.output_schema == local.output_schema


def test_lock_mismatches_and_missing_payloads(fixture, cache, tmp_path):
    _, _, wheel, lock, _, _, _ = fixture
    assert_runtime(environment_lock())
    missing = json.loads(lock)
    missing["packages"].pop("numpy")
    with pytest.raises(ValueError, match="Unpinned.*numpy"):
        assert_runtime(json.dumps(missing).encode())
    changed = json.loads(lock)
    changed["packages"]["machine-learning-lib"]["sha256"] = "0" * 64
    bad = json.dumps(changed).encode()
    with pytest.raises(ValueError, match="machine-learning-lib==.*isolated=True"):
        assert_runtime(bad)
    with pytest.raises(ValueError, match="machine-learning-lib=="):
        prepare_environment(bad, wheel, cache_dir=cache)
    changed = json.loads(lock)
    changed["platform"] = "unsupported"
    with pytest.raises(ValueError, match="requires platform"):
        prepare_environment(json.dumps(changed).encode(), wheel, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="wheel differs"):
        prepare_environment(lock, replace(wheel, sha256="b" * 64), cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_evaluator_only_change_and_installed_wheel_integrity(fixture, cache):
    _, _, wheel, lock, _, _, evaluator_only = fixture
    baseline = prepare_environment(lock, wheel, cache_dir=cache)
    other = prepare_environment(lock, evaluator_only, cache_dir=cache)
    assert other != baseline
    installed = environment._site(other.parent.parent) / "example_ml/evaluators/units.py"
    with installed.open("a", encoding="utf-8") as stream:
        stream.write("\n# Unexpected local edit\n")
    with pytest.raises(ValueError, match="wheel file differs"):
        prepare_environment(lock, evaluator_only, cache_dir=cache)

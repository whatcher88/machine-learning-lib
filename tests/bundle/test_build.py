import json
from io import BytesIO
from zipfile import ZipFile

import pytest

from machine_learning_lib.artifacts import build, build_wheel


def test_cache_tracks_package_inputs_not_recipes(example_project, example_request, monkeypatch):
    package = example_request.components_package
    cache = example_project / ".ml/wheels"
    source = example_project / "src/example_ml"
    builds = []
    real_build = build._build

    def count_build(*args):
        builds.append(args[0])
        real_build(*args)

    monkeypatch.setattr(build, "_build", count_build)
    first = build_wheel(example_project, package, cache_dir=cache)
    (example_project / "templates/base.yaml").write_text("problem: changed")
    (example_project / "mlproject.yaml").write_text("profiles: {}")
    (example_project / "dataset.duckdb").write_bytes(b"prepared rows")
    # The leaderboard of a model folder is edited often, and no model code reads it.
    (example_project / "leaderboard.yaml").write_text("name: units\nversion: 2\n")
    assert build_wheel(example_project, package, cache_dir=cache) == first
    assert len(builds) == 1

    exports = source / "evaluators/__init__.py"
    exports.write_text(exports.read_text() + "\nfrom . import units\n")
    second = build_wheel(example_project, package, cache_dir=cache)
    assert len(builds) == 2
    assert second.version == first.version
    assert second.sha256 != first.sha256
    with ZipFile(BytesIO(second.data)) as wheel:
        assert wheel.read("example_ml/evaluators/__init__.py") == exports.read_bytes()

    (source / "generated.yaml").write_bytes(b"scale: 2")
    third = build_wheel(example_project, package, cache_dir=cache)
    assert len(builds) == 3
    assert third.sha256 != second.sha256
    with ZipFile(BytesIO(third.data)) as wheel:
        assert wheel.read("example_ml/generated.yaml") == b"scale: 2"

    build_wheel(example_project, package, cache_dir=cache, settings={"mode": "release"})
    assert len(builds) == 4


def test_parent_source_and_cache_integrity(example_project, tmp_path):
    project = example_project / "projects/demo"
    project.mkdir(parents=True)
    cache = tmp_path / "cache"
    wheel = build_wheel(project, "example_ml", cache_dir=cache)
    cached, = cache.glob("*/*.whl")
    assert cached.read_bytes() == wheel.data
    cached.write_bytes(wheel.data + b"changed")
    with pytest.raises(ValueError, match="Cached wheel digest"):
        build_wheel(project, "example_ml", cache_dir=cache)


def test_ambiguous_owner(example_project, tmp_path, monkeypatch):
    monkeypatch.setattr(build.metadata, "packages_distributions", lambda: {"example_ml": ["other"]})
    with pytest.raises(ValueError, match="Ambiguous distribution"):
        build_wheel(example_project, "example_ml", cache_dir=tmp_path / "cache")


def test_installed_distribution_needs_retained_original(example_project, tmp_path, monkeypatch):
    wheel = build_wheel(example_project, "example_ml", cache_dir=tmp_path / "cache")
    retained = tmp_path / wheel.filename
    retained.write_bytes(wheel.data)
    info = tmp_path / "example_ml-1.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: example-ml\nVersion: 1.0.0\n")
    (info / "top_level.txt").write_text("example_ml\n")
    (info / "direct_url.json").write_text(json.dumps({
        "url": retained.as_uri(), "archive_info": {"hashes": {"sha256": wheel.sha256}},
    }))
    monkeypatch.syspath_prepend(str(tmp_path))
    assert build_wheel(tmp_path, "example_ml", cache_dir=tmp_path / "unused") == wheel
    retained.write_bytes(wheel.data + b"changed")
    with pytest.raises(ValueError, match="Installed distribution differs"):
        build_wheel(tmp_path, "example_ml", cache_dir=tmp_path / "unused")
    retained.unlink()
    with pytest.raises(ValueError, match="Missing original wheel"):
        build_wheel(tmp_path, "example_ml", cache_dir=tmp_path / "unused")

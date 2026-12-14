import json
import pickle
import shutil
import sys
import tarfile
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from machine_learning_lib.artifacts import ArchiveWriter, build_wheel, verify_archive
from machine_learning_lib.types import ModelReader, ModelWriter, VerifiedArchive

SYMBOL = {
    "kind": "postprocessor", "name": "expected_units",
    "module": "example_ml.postprocessors.units", "qualname": "ExpectedUnits",
}
LOCK = json.dumps({
    "python": "3.11.8", "platform": sys.platform,
    "packages": {
        "machine-learning-lib": {"version": "0.1.0.dev0", "sha256": "a" * 64},
        "pandas": {"version": "3.0.3", "sha256": "b" * 64},
    },
}).encode()
SCHEMA = {"names": ["visits", "price"], "positive_class": 1}
STATE = {"coefficients": [0.25, -0.5], "intercept": 1.0}


def save(writer: ModelWriter):
    writer.write_bytes("model.pkl", pickle.dumps(STATE))


def load(reader: ModelReader):
    return pickle.loads(reader.read_bytes("model.pkl"))


def bundle(wheel, package="example_ml"):
    writer = ArchiveWriter()
    save(writer)
    return writer.finish(
        components_package=package, wheel=wheel, schema=SCHEMA, environment_lock=LOCK,
        codec="fixture", codec_version=1, components=[SYMBOL] if package else [],
        assets={"routing/policy.json": b"{}"},
    )


def digest(data):
    return sha256(data).hexdigest()


@pytest.fixture
def wheel(example_project, example_request, tmp_path):
    return build_wheel(
        example_project, example_request.components_package, cache_dir=tmp_path / "cache",
    )


def test_whole_wheel_and_model_restore_without_checkout(wheel, example_project, tmp_path):
    shutil.rmtree(example_project)
    shutil.rmtree(tmp_path / "cache")
    data = bundle(wheel)
    trusted = digest(data)
    verified: VerifiedArchive = verify_archive(data, trusted_sha256=trusted)
    assert verified.data == data and verified.sha256 == trusted
    assert load(verified) == STATE
    assert json.loads(verified.read_bytes("schema.json")) == SCHEMA
    assert verified.read_bytes("environment.lock") == LOCK
    assert verified.read_bytes("assets/routing/policy.json") == b"{}"
    with pytest.raises(KeyError):
        verified.read_bytes("missing")
    manifest = verified.manifest
    assert manifest["schema_version"] == manifest["codec_version"] == 1
    assert manifest["codec"] == "fixture"
    assert manifest["components"] == [{**SYMBOL, "package_sha256": digest(wheel.data)}]
    assert manifest["wheel"] == {
        "path": "packages/example_ml-1.0.0-py3-none-any.whl",
        "distribution": "example-ml", "version": "1.0.0", "package": "example_ml",
        "tags": ["py3-none-any"], "sha256": digest(wheel.data),
    }
    assert set(manifest["files"]) == {
        "schema.json", "environment.lock", "model.pkl", "assets/routing/policy.json", wheel.path,
    }
    for path, descriptor in manifest["files"].items():
        payload = verified.read_bytes(path)
        assert descriptor == {"sha256": digest(payload), "size_bytes": len(payload)}
    assert verified.read_bytes(wheel.path) == wheel.data
    with ZipFile(BytesIO(wheel.data)) as package:
        assert {
            "example_ml/__init__.py", "example_ml/evaluators/__init__.py",
            "example_ml/evaluators/units.py", "example_ml/postprocessors/__init__.py",
            "example_ml/postprocessors/units.py",
        } <= set(package.namelist())
    manifest["wheel"]["version"] = "changed"
    assert verified.manifest["wheel"]["version"] == "1.0.0"


def test_builtin_only(tmp_path):
    cache = tmp_path / "cache"
    wheel = build_wheel(tmp_path / "absent", None, cache_dir=cache)
    assert wheel is None and not cache.exists()
    data = bundle(wheel, package=None)
    verified = verify_archive(data, trusted_sha256=digest(data))
    assert verified.manifest["wheel"] is None
    assert not any(path.startswith("packages/") for path in verified.manifest["files"])
    assert load(verified) == STATE


def test_state_names_and_multiple_files():
    writer = ArchiveWriter()
    for name in ("../state", "packages/a.whl", "manifest.json", "assets/model.pkl"):
        with pytest.raises(ValueError):
            writer.write_bytes(name, b"")
    writer.write_bytes("state.bin", b"\x00fixture\xff")
    writer.write_bytes("estimator/classes.json", b"[0, 1]")
    with pytest.raises(ValueError, match="Duplicate"):
        writer.write_bytes("state.bin", b"")
    data = writer.finish(
        components_package=None, wheel=None, schema=SCHEMA, environment_lock=LOCK,
        codec="binary", codec_version=2,
    )
    verified = verify_archive(data, trusted_sha256=digest(data))
    assert verified.read_bytes("state.bin") == b"\x00fixture\xff"
    assert verified.read_bytes("estimator/classes.json") == b"[0, 1]"


def test_requires_runtime_pins():
    writer = ArchiveWriter()
    save(writer)
    lock = json.loads(LOCK)
    del lock["packages"]["pandas"]["sha256"]
    with pytest.raises(ValueError, match="runtime pin for pandas"):
        writer.finish(
            components_package=None, wheel=None, schema=SCHEMA,
            environment_lock=json.dumps(lock).encode(), codec="fixture", codec_version=1,
        )


def test_no_rebuild_or_substitution_at_publication(wheel):
    with pytest.raises(ValueError, match="Missing training wheel"):
        bundle(None)
    with pytest.raises(ValueError, match="Wheel metadata or digest"):
        bundle(replace(wheel, data=wheel.data + b"changed"))
    with pytest.raises(ValueError, match="Unexpected wheel"):
        bundle(wheel, package=None)


def test_storage_fixture_is_not_a_verified_model(sample_archive):
    with pytest.raises(ValueError):
        verify_archive(sample_archive, trusted_sha256=digest(sample_archive))


def test_check_trust_before_parsing(wheel, monkeypatch):
    data = bundle(wheel)
    monkeypatch.setattr(tarfile, "open", lambda *a, **kw: pytest.fail("opened untrusted data"))
    for payload, trust in [(data, None), (data, "0" * 64), (data + b"x", digest(data))]:
        with pytest.raises(ValueError, match="trusted record"):
            verify_archive(payload, trusted_sha256=trust)


def repack(members, extra=None):
    out = BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))
        if extra is not None:
            archive.addfile(extra)
    return out.getvalue()


def test_integrity_before_consumer_import_or_deserialization(wheel, monkeypatch):
    class NoProject:
        def find_spec(self, fullname, path, target=None):
            if fullname.split(".")[0] == "example_ml":
                pytest.fail(f"Imported {fullname} during verification")

    monkeypatch.setattr(sys, "meta_path", [NoProject(), *sys.meta_path])
    monkeypatch.setattr(pickle, "loads", lambda *args: pytest.fail("deserialized model"))
    original = bundle(wheel)
    with tarfile.open(fileobj=BytesIO(original)) as tar:
        members = {item.name: tar.extractfile(item).read() for item in tar}

    def reject(changed, message, extra=None):
        # Deliberately match the outer hash to exercise internal checks independently.
        data = repack(changed, extra)
        with pytest.raises(ValueError, match=message):
            verify_archive(data, trusted_sha256=digest(data))

    for path in members.keys() - {"manifest.json"}:
        payload = members[path]
        changed = bytes([payload[0] ^ 1]) + payload[1:]
        reject({**members, path: changed}, "Size or digest")
    reject({k: v for k, v in members.items() if k != wheel.path}, "Missing or undeclared")
    reject({**members, "extra": b""}, "undeclared")
    reject(members, "Duplicate", tarfile.TarInfo("model.pkl"))
    for name in ("/absolute", "../file", "a/../b", "a//b", "a\\b", "C:/file"):
        reject(members, "Unsafe", tarfile.TarInfo(name))
    for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.DIRTYPE, tarfile.FIFOTYPE):
        extra = tarfile.TarInfo("other")
        extra.type = kind
        reject(members, "regular file", extra)

    manifest = json.loads(members["manifest.json"])
    for field, value, reason in [
        ("schema_version", 2, "schema version"), ("codec_version", 0, "codec version"),
        ("wheel", None, "Missing training wheel"),
        ("wheel", {**manifest["wheel"], "version": "2.0"}, "Wheel metadata"),
        ("components", [{**SYMBOL, "package_sha256": "0" * 64}], "training wheel"),
    ]:
        changed = json.dumps({**manifest, field: value}).encode()
        reject({**members, "manifest.json": changed}, reason)
    manifest["files"]["model.pkl"]["size_bytes"] += 1
    reject({**members, "manifest.json": json.dumps(manifest).encode()}, "Size or digest")

    # Rename the member and its references consistently, preserving its real digest.
    manifest = json.loads(members["manifest.json"])
    incompatible = wheel.path.replace("py3-none-any", "cp27-cp27m-win32")
    members[incompatible] = members.pop(wheel.path)
    manifest["files"][incompatible] = manifest["files"].pop(wheel.path)
    manifest["wheel"].update(path=incompatible, tags=["cp27-cp27m-win32"])
    reject({**members, "manifest.json": json.dumps(manifest).encode()}, "Incompatible wheel tags")

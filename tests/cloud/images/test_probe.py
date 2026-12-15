"""Run the installed inspection code without a container daemon or a project path."""

import json
import subprocess
from hashlib import sha256

from machine_learning_lib.backends.cloud.build import Evidence
from machine_learning_lib.runtime import environment_lock, prepare_environment

SCRIPT = """
from pathlib import Path
from machine_learning_lib.backends.cloud.build import TargetLock
from machine_learning_lib.backends.cloud.build.probe import inspect_image, seal
root = Path.cwd()
if not (root / "environment.lock").exists():
    target = TargetLock.model_validate_json((root / "target.json").read_bytes())
    (root / "environment.lock").write_bytes(seal(root, target, base=False))
print(inspect_image(root).model_dump_json())
"""


def test_fresh_interpreter_verifies_wheel_runtime_and_exports(tmp_path, project, wheel, target):
    lock = environment_lock(wheel)
    python = prepare_environment(lock, wheel)
    root = tmp_path / "ml-image"
    root.mkdir()
    (root / "target.json").write_text(target.model_dump_json())
    (root / "base.lock").write_bytes(environment_lock())
    retained = tmp_path / "wheelhouse" / wheel.filename
    retained.parent.mkdir()
    retained.write_bytes(wheel.data)
    project.root.rename(tmp_path / "source-unavailable")

    def inspect():
        return subprocess.run(
            [str(python), "-I", "-B", "-W", "error", "-c", SCRIPT],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

    result = inspect()
    assert result.returncode == 0, result.stderr
    found = Evidence.model_validate_json(result.stdout)
    assert found.catalog == target.consumer.catalog
    assert found.device == "cpu"
    assert found.runtime_digest == sha256(lock).hexdigest()
    assert found.package_digest == wheel.sha256
    assert found.package_versions == {
        k: v["version"] for k, v in json.loads(lock)["packages"].items()
    }

    retained.write_bytes(wheel.data + b"changed")
    bad = inspect()
    assert bad.returncode and "hash" in bad.stderr, bad.stderr
    retained.write_bytes(wheel.data)
    payload = json.loads(lock)
    payload["packages"]["machine-learning-lib"]["sha256"] = "0" * 64
    (root / "environment.lock").write_text(json.dumps(payload))
    bad = inspect()
    assert bad.returncode and "machine-learning-lib" in bad.stderr, bad.stderr


def test_device_evidence_is_not_a_requested_device(monkeypatch):
    import sys
    from types import SimpleNamespace

    from machine_learning_lib.backends.cloud.build.probe import installed_device

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(cuda=None))
    )
    assert installed_device({"torch": "2.5"}) == "cpu"
    sys.modules["torch"].version.cuda = "12.4"
    assert installed_device({"torch": "2.5"}) == "cuda"
    assert installed_device({}) == "cpu"

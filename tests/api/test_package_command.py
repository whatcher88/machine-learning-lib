"""ml package saves the package of a file and prints what it saved."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import machine_learning_lib as ml


def cli(project, *args, check=True):
    result = subprocess.run(
        [sys.executable, "-I", "-m", "machine_learning_lib", *args,
         "--project", str(project), "--json"],
        check=False,
        capture_output=True,
        text=True,
        cwd=project.parent,
    )
    if check:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode == 2
    return json.loads(result.stderr.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return Path(os.environ.get("ML_TEST_CACHE", tmp_path_factory.mktemp("package-command-cache")))


@pytest.fixture
def local(example_project, monkeypatch, cache):
    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    return ml.project(example_project)


def test_the_command_saves_a_package(local):
    units = local.run("example.regression", request_id="units")
    folder = local.root / "packages"
    folder.mkdir()
    (folder / "d.yaml").write_text(f"models:\n  units: {units.model_uri}\n")

    saved = cli(local.root, "package", "d")
    assert (saved["name"], saved["version"], saved["created"]) == ("d", 1, True)
    assert len(saved["sha256"]) == 64
    assert saved["join"] == {"formula": "units", "parameters": {}}
    assert [(m["name"], m["run"], m["project"]) for m in saved["models"]] == [
        ("units", units.run_id, "example")
    ]
    assert cli(local.root, "package", "d")["created"] is False

    error = cli(local.root, "package", "missing", check=False)
    assert error["error"] == "ConfigError"
    assert "missing.yaml" in error["message"]

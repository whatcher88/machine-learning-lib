"""Only the local fixture is built. No Docker daemon or AWS client is needed."""

import os
from hashlib import sha256
from pathlib import Path

import pytest
import yaml

from machine_learning_lib.artifacts import build_wheel
from machine_learning_lib.config import open_project
from machine_learning_lib.runtime import default_cache_dir

BASE = "ml-cpu@sha256:" + "2" * 64


@pytest.fixture
def project(example_project, monkeypatch, tmp_path):
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    marker = example_project / "mlproject.yaml"
    data = yaml.safe_load(marker.read_text())
    overlay = yaml.safe_load(
        (Path(__file__).parents[2] / "fixtures/sagemaker.yaml").read_text()
    )
    data["images"] = overlay["images"]
    data["profiles"].update(overlay["profiles"])
    marker.write_text(yaml.safe_dump(data))
    return open_project(example_project)


@pytest.fixture
def wheel(project):
    return build_wheel(project.root, "example_ml", cache_dir=default_cache_dir() / "wheels")


@pytest.fixture
def target(wheel):
    from machine_learning_lib.backends.cloud.build import TargetLock
    from machine_learning_lib.backends.cloud.images import Export

    return TargetLock(
        schema_version=1,
        base_image=BASE,
        device="cpu",
        wheels={wheel.filename: sha256(wheel.data).hexdigest()},
        consumer={
            "filename": wheel.filename,
            "package": wheel.package,
            "catalog": (
                Export(
                    kind="evaluator",
                    name="unit_errors",
                    path="example_ml.evaluators.units.UnitErrors",
                ),
                Export(
                    kind="postprocessor",
                    name="expected_units",
                    path="example_ml.postprocessors.units.ExpectedUnits",
                ),
            ),
        },
    )

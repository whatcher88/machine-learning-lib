"""Exercise the training boundary with the real retained wheel, from an empty directory."""

import json
import subprocess
from hashlib import sha256
from shutil import copytree

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.artifacts import build_wheel
from machine_learning_lib.backends.cloud.objects import read_inputs, stage
from machine_learning_lib.backends.cloud.outputs import CloudSource, publish_outputs
from machine_learning_lib.backends.cloud.request import TrainingRequest
from machine_learning_lib.results import ResultStore
from machine_learning_lib.runtime import default_cache_dir, environment_lock, prepare_environment

INSTALLED = """
import json, sys
from pathlib import Path
from machine_learning_lib.artifacts import read_wheel
from machine_learning_lib.backends.cloud.request import TrainingRequest
from machine_learning_lib.backends.cloud.worker import execute
from machine_learning_lib.results import ResultStore

plan = json.loads(Path("plan.json").read_bytes())
job = TrainingRequest.model_validate_json(Path("job.json").read_bytes())
wheel = next(Path.cwd().glob("*.whl"))
retained = read_wheel(wheel.name, wheel.read_bytes(), plan["components_package"])
execute(job, plan, Path("snapshot.parquet"), image_uri=sys.argv[1],
        lock=Path("environment.lock").read_bytes(), wheel=retained,
        store=ResultStore(Path("result.duckdb"), job.project_name))
"""


@pytest.mark.parametrize("task", ["train", "cross_validation"])
def test_offline_parity_and_recovery_on_another_machine(cloud, objects, task, tmp_path):
    root, _, receipt = cloud
    cache = default_cache_dir()
    wheel = build_wheel(root, "example_ml", cache_dir=cache / "wheels")
    lock = environment_lock(wheel)
    python = prepare_environment(lock, wheel)
    receipt["runtime_digest"] = sha256(lock).hexdigest()
    (root / "cpu.json").write_text(json.dumps(receipt))
    fresh = copytree(root, tmp_path / "fresh")
    baseline = ml.run("example.baseline", project=root, task=task)
    plan = ml.validate(
        "example.baseline", profile="remote", project=root, task=task, request_id="remote-example"
    )
    # A replacement training job starts on a new machine with no previous DuckDB.
    if task == "train":
        job = TrainingRequest.from_plan(plan, run_id="remote-two", attempt=2, retry_of="remote-one")
    else:
        job = TrainingRequest.from_plan(plan, run_id="remote-one", attempt=1)
    inputs = stage(objects, job, plan, (root / "data/rows.parquet").read_bytes())
    resolved, data = read_inputs(objects, inputs)
    work = tmp_path / "isolated"
    work.mkdir()
    (work / "snapshot.parquet").write_bytes(data)
    (work / "job.json").write_text(job.model_dump_json())
    (work / "plan.json").write_text(json.dumps(resolved))
    (work / wheel.filename).write_bytes(wheel.data)
    (work / "environment.lock").write_bytes(lock)
    expected = {key: baseline.table(key) for key in baseline.artifacts if key != "model"}
    root.rename(tmp_path / "unavailable")
    result = ResultStore(work / "result.duckdb", job.project_name)

    def launch(image):
        return subprocess.run(
            [str(python), "-I", "-B", "-W", "error", "-c", INSTALLED, image],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
        )

    bad = launch(job.image_uri[:-1] + "2")
    assert bad.returncode and "image identity" in bad.stderr, bad.stderr
    assert not result.path.exists()
    good = launch(job.image_uri)
    assert good.returncode == 0, good.stderr
    publish_outputs(objects, inputs, result)
    source = CloudSource(objects, project_name="example")
    for status in ("imported", "refreshed"):
        rows = ml.sync(source=source, project=fresh, run_id=job.run_id)
        assert rows[0]["status"] == status, rows
    imported = ResultStore(ml.project(fresh).results_path, job.project_name).get_manifest(
        job.run_id
    )
    assert (imported["attempt"], imported["retry_of"]) == (job.attempt, job.retry_of)
    restored = ml.get_run(job.run_id, project=fresh)
    assert restored.metrics == pytest.approx(baseline.metrics, rel=1e-12, abs=1e-12)
    assert restored.backend == "sagemaker"
    pd.testing.assert_frame_equal(restored.table("predictions"), expected["predictions"])
    if task == "train":
        features = pd.read_parquet(fresh / "data/rows.parquet").set_index("id")[["visits", "price"]]
        with ml.load(restored.model_uri, project=fresh, isolated=True) as model:
            assert model.predict(features).keys.equals(features.index)
    else:
        assert restored.model_uri is None
        pd.testing.assert_frame_equal(restored.table("folds"), expected["folds"])

"""The local public handoff runs against installed wheels outside the source tree."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.api.locations import resolve_archive, result_store
from machine_learning_lib.artifacts import read_wheel
from machine_learning_lib.runtime import prepare_environment


def cli(project, *args, check=True):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "machine_learning_lib",
            *args,
            "--project",
            str(project),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=project.parent,
    )
    if check:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode != 0
    return json.loads(result.stderr.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return Path(os.environ.get("ML_TEST_CACHE", tmp_path_factory.mktemp("public-ml-cache")))


@pytest.fixture
def local(example_project, monkeypatch, cache):
    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    return ml.project(example_project)


def test_public_local_run_and_both_loading_modes(local, cache, tmp_path):
    root = local.root
    model = "example.baseline"
    plan = ml.validate(model, project=root, request_id="demo")
    flags = ("--profile", "local", "--task", "train", "--request-id", "demo")
    preview = cli(root, "validate", model, "--show-resolved", *flags)
    assert plan == preview
    assert plan["sources"]["pipeline.estimator.name"].endswith("base.yaml")
    assert plan["package_digest"]
    assert not local.results_path.exists()
    assert {entry["name"] for entry in cli(root, "components", "--kind", "estimator")} >= {
        "logistic_regression",
        "linear_regression",
    }
    assert not local.results_path.exists()

    trained = cli(root, "run", model, *flags)
    run_id = trained["run_id"]
    result = local.run(model, request_id="demo")
    assert run_id == result.run_id
    assert result.status == "completed"
    assert result.model_uri == f"duckdb://results/{run_id}/model"
    assert not list(root.rglob("*.tar.gz")) or list(root.rglob("*.tar.gz")) == [
        root / "sample.tar.gz"
    ]
    inspected = cli(root, "inspect", run_id)
    assert inspected["plan"] == plan
    assert inspected["metrics"] == result.metrics
    assert inspected["tables"]["predictions"]["row_count"] == 4
    assert local.get_run(run_id).metrics == trained["metrics"]
    expected = result.table("predictions")
    rows = pd.read_parquet(root / "data/rows.parquet").set_index("id")
    X = rows.loc[expected.index, ["visits", "price"]]
    actual_mae = (rows.loc[expected.index, "units"] - expected.value).abs().mean()
    assert result.metrics["test/units_mae"] == pytest.approx(actual_mae)

    evaluated = local.run(model, task="evaluate", source=run_id)
    assert evaluated.metrics == result.metrics
    assert evaluated.model_uri is None
    assert "model" not in evaluated.artifacts
    frozen = cli(root, "run", model, "--task", "evaluate", "--source", run_id)
    assert frozen["metrics"] == evaluated.metrics
    assert frozen["model_uri"] is None
    with pytest.raises(ValueError, match="Frozen model schema"):
        local.validate("example.regression", task="evaluate", source=run_id)
    assert (
        ml.inspect_run(evaluated.run_id, project=root)["plan"]["source_sha256"]
        == trained["artifacts"]["model"]["sha256"]
    )

    with pytest.raises(ValueError, match="Conflicting"):
        local.run("example.regression", request_id="demo")
    exported = Path(cli(root, "export", run_id, "model")["path"])
    archived = resolve_archive(result.model_uri, local)
    assert exported.read_bytes() == archived.data
    assert sha256(archived.data).hexdigest() == result_store(local).trusted_digest(run_id)
    assert Path(cli(root, "export", run_id, "predictions", "--format", "csv")["path"]).is_file()
    original = root / "src"
    original.rename(root / "no-source")
    (root / "data").rename(root / "no-input")
    # Both modes must use only retained state and the project-bound trust record.
    with local.load(exported.as_uri(), isolated=True) as loaded:
        pd.testing.assert_frame_equal(loaded.predict(X).fields, expected, check_exact=True)
    assert loaded.closed
    with pytest.raises(RuntimeError, match="closed"):
        loaded.predict(X)
    with local.load(
        "s3://fixture/artifact", read_object=lambda _: archived.data, isolated=True
    ) as remote:
        pd.testing.assert_frame_equal(remote.predict(X).fields, expected, check_exact=True)
    with pytest.raises(ValueError, match="trusted"):
        local.load("s3://fixture/unknown", read_object=lambda _: b"changed", isolated=True)
    with pytest.raises(ValueError, match="isolated"):
        local.load(result.model_uri)

    filename = archived.manifest["wheel"]["path"]
    wheel = read_wheel(Path(filename).name, archived.read_bytes(filename), "example_ml")
    python = prepare_environment(archived.read_bytes("environment.lock"), wheel, cache_dir=cache)
    X.to_parquet(tmp_path / "score.parquet")
    subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            """
import sys
import pandas as pd
import machine_learning_lib as ml
with ml.load(sys.argv[1], project=sys.argv[2]) as model:
    assert "example_ml.evaluators" not in sys.modules
    model.predict(pd.read_parquet("score.parquet")).fields.to_parquet("replay.parquet")
""",
            result.model_uri,
            str(root),
        ],
        cwd=tmp_path,
        check=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "replay.parquet"), expected, check_exact=True
    )


def test_cli_validation_reports_failure_without_reservation(local):
    error = cli(local.root, "validate", "example.baseline", "--profile", "absent", check=False)
    assert "absent" in error["message"]
    assert not local.results_path.exists()


def test_mixed_regression_and_scoring_only_frame(example_project, cache, monkeypatch):
    import yaml

    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    marker = example_project / "mlproject.yaml"
    config = yaml.safe_load(marker.read_text())
    del config["components"]
    marker.write_text(yaml.safe_dump(config))
    project = ml.project(example_project)
    model = "example.mixed"
    (project.templates / f"{model}.yaml").write_text("""
extends: example.regression.yaml
model_name: example.mixed
profile: local
dataset:
  source: {name: frame}
  label: {units: items}
  features: [visits, price, city]
  scoring_weight_column: volume
  weight_column: importance
pipeline:
  preprocessors:
    - columns: [visits, price]
      steps:
        - name: imputer
          parameters: {strategy: median}
        - name: standard_scaler
    - columns: [city]
      steps: [{name: one_hot_encoder}]
trainer:
  filters:
    train: ["eligible == 1"]
    eval: ["volume > 0"]
  strategy: {optimize: mae, direction: min}
evaluation:
  metrics: [{name: mae}, {name: mse}]
  segments: [city]
tasks:
  train:
    outputs: {predictions: true, feature_importance: true, training_history: true}
  evaluate:
    outputs: {predictions: true}
""")
    rows = pd.read_parquet(project.root / "data/rows.parquet")
    rows["city"] = ["north", "south", None, "north", "south"] * 2 + ["west", "north", None, "south"]
    rows["eligible"] = (rows.id != "r02").astype(int)
    rows["importance"] = 1.0
    rows["volume"] = [1] * 10 + [4, 2, 0, 1]
    rows["price"] = rows.price.astype(float)
    rows.loc[rows.id == "r03", "price"] = float("nan")
    trained = project.run(model, frame=rows)
    assert trained.status == "completed"
    assert set(trained.table("segments").unit) == {"items", "items²"}
    assert trained.diagnostics["feature_importance"]["status"] == "unavailable"
    assert trained.diagnostics["training_history"]["status"] == "unavailable"
    predicted = trained.table("predictions")
    assert list(predicted.index) == ["r11", "r12", "r14"]
    scored = rows.set_index("id").loc[predicted.index]
    errors = (predicted.value - scored.units).abs()
    assert trained.metrics["test/mae"] == pytest.approx(
        (errors * scored.volume).sum() / scored.volume.sum()
    )
    train_plan = ml.inspect_run(trained.run_id, project=project)["plan"]
    assert train_plan["package_digest"] is None
    with project.load(trained.model_uri) as frozen:
        assert frozen.output_schema.problem == "regression"
        assert tuple(frozen.input_schema.vocabularies["city"]) == ("north", "south")
        replay = frozen.predict(scored[["visits", "price", "city"]])
        pd.testing.assert_frame_equal(replay.fields, predicted, check_exact=True)
    test = rows.loc[rows.id >= "r11"].drop(columns=["importance", "eligible"])
    evaluated = project.run(model, frame=test, task="evaluate", source=trained.run_id)
    assert evaluated.model_uri is None
    assert evaluated.metrics == trained.metrics
    assert evaluated.diagnostics["source_sha256"] == trained.artifacts["model"].sha256
    eval_plan = ml.inspect_run(evaluated.run_id, project=project)["plan"]
    assert eval_plan["fingerprints"]["scoring"] == train_plan["fingerprints"]["scoring"]
    pd.testing.assert_frame_equal(evaluated.table("predictions"), predicted, check_exact=True)


def test_cross_validation_cli_and_duckdb_share_one_summary(local):
    model = "example.baseline"
    flags = ("--task", "cross_validation", "--request-id", "cv-example")
    plan = cli(local.root, "validate", model, "--show-resolved", *flags)
    train = ml.validate(model, project=local.root)
    assert plan["fingerprints"]["scoring"] == train["fingerprints"]["scoring"]
    assert plan["fingerprints"]["membership"] != train["fingerprints"]["membership"]
    assert len(plan["partitions"]["folds"]) == 2
    assert not local.results_path.exists()

    summary = cli(local.root, "run", model, *flags)
    result = local.run(model, task="cross_validation", request_id="cv-example")
    assert result.run_id == summary["run_id"]
    assert result.model_uri is None
    assert set(result.artifacts) == {"folds", "predictions"}
    assert result.selected_point == "all_folds"
    assert summary["headline"] == vars(result.headline)
    assert summary["headline"] == cli(local.root, "inspect", result.run_id)["headline"]
    folds = result.table("folds")
    assert folds.fold.tolist() == [0, 1]
    assert folds.train_rows.tolist() == [2, 5]
    assert folds.validation_rows.tolist() == [3, 3]
    assert folds.test_rows.tolist() == [4, 4]
    predictions = result.table("predictions")
    assert predictions.index.names == ["fold", "id"]
    rows = pd.read_parquet(local.root / "data/rows.parquet").set_index("id")
    for i, frame in predictions.groupby(level="fold"):
        values = frame.droplevel("fold").value
        assert values.index.tolist() == plan["partitions"]["partitions"]["test"]
        expected = (rows.loc[values.index, "units"] - values).abs().mean()
        assert folds.loc[i, "test/units_mae"] == pytest.approx(expected)
    assert result.headline.value == pytest.approx(folds["test/units_mae"].mean())
    assert result.headline.std == pytest.approx(folds["test/units_mae"].std(ddof=1))
    assert result.metrics["test/units_mae"] == result.headline.value
    assert result.metrics["validation/units_mae"] == pytest.approx(folds["validation/units_mae"].mean())
    assert len(cli(local.root, "table", result.run_id, "folds")) == 2

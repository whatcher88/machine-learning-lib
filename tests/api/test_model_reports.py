"""Exercise the installed worker and stored reports through the public interfaces."""

import json
import os
import shutil
import subprocess
import sys
from datetime import date, timedelta
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.api.locations import resolve_archive
from machine_learning_lib.artifacts import read_wheel
from machine_learning_lib.runtime import prepare_environment


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return Path(os.environ.get("ML_TEST_CACHE", tmp_path_factory.mktemp("reports-cache")))


@pytest.fixture
def project(tmp_path, monkeypatch, cache):
    monkeypatch.setenv("ML_CACHE_DIR", str(cache))
    (tmp_path / "mlproject.yaml").write_text(
        "project_name: sample\nprofiles: {local: {backend: local}}\n"
    )
    (tmp_path / "templates").mkdir()
    return ml.project(tmp_path)


def snapshot(project):
    i = np.arange(120)
    frame = pd.DataFrame(
        {
            "id": i,
            "day": [date(2026, 1, 1) + timedelta(days=int(n // 6)) for n in i],
            "signal": (i % 3 - 1).astype(float),
            "region": np.array(["A", "B", "C", "B"])[i % 4],
            "volume": i % 7 + 1,
            "outcome": np.array(["blue", "green", "red"])[i % 3],
        }
    )
    frame.loc[frame.id >= 108, "region"] = "new"
    frame.to_parquet(project.root / "rows.parquet", index=False)
    return frame.set_index("id")


def recipe(name, params, *, categorical=True):
    return {
        "model_name": "sample",
        "profile": "local",
        "problem": "multiclass",
        "dataset": {
            "key": ["id"],
            "source": {"name": "parquet", "uri": "rows.parquet"},
            "features": ["signal", "region"] if categorical else ["signal"],
            "context": ["region"] if not categorical else [],
            "label": {"column": "outcome", "classes": ["red", "blue", "green"], "horizon_days": 1},
            "train_period": "day < '2026-01-19'",
            "test_period": "day >= '2026-01-19'",
            "split": {"method": "time_based", "time_col": "day", "validation_start": "2026-01-15"},
        },
        "pipeline": {"estimator": {"name": name, "parameters": params}},
        "trainer": {"seed": 101, "strategy": {"optimize": "log_loss"}, "inner_validation_days": 2},
        "evaluation": {
            "metrics": [{"name": "log_loss"}, {"name": "accuracy"}],
            "weight_by": "volume",
        },
        "tasks": {
            "train": {
                "outputs": {
                    "predictions": True,
                    "training_history": True,
                    "feature_importance": True,
                }
            }
        },
    }


def write(project, doc):
    path = project.templates / "sample.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_segment_replay_uses_pinned_recipe_and_same_score(project):
    snapshot(project)
    doc = recipe("random_forest", {"n_estimators": 5}, categorical=False)
    del doc["trainer"]["inner_validation_days"]
    doc["evaluation"]["segments"] = ["region"]
    path = write(project, doc)
    result = project.run("sample")
    baseline = result.table("segments")
    assert set(result.table("segments", dimension="region").dimension) == {"region"}
    assert result.table("feature_importance").source_feature.tolist() == ["signal"]
    assert result.diagnostics["training_history"]["status"] == "unavailable"
    assert result.metrics["test/accuracy"] == 1.0
    before = ml.inspect_run(result.run_id, project=project)["plan"]
    path.rename(project.templates / "retired.yaml")
    review = project.root / "review.yaml"
    review.write_text(
        "evaluation:\n  segments:\n    Signal:\n      any: 'signal >= -1'\n      high: 'signal > 0'\n"
    )
    report = project.run(
        "sample", task="evaluate", source_run_id=result.run_id, segments_file=review
    )
    assert report.model_uri is None and report.metrics == result.metrics
    new = report.table("segments", dimension="Signal")
    assert set(new.label) == {"any", "high"} and set(new.overlap_rows) == {4}
    assert report.diagnostics["source_run_id"] == result.run_id
    after = ml.inspect_run(report.run_id, project=project)["plan"]
    assert before["segment_digest"] != after["segment_digest"]
    for name in ("evaluation", "scoring", "recipe"):
        assert before["fingerprints"][name] == after["fingerprints"][name]
    pd.testing.assert_frame_equal(baseline, project.get_run(result.run_id).table("segments"))
    output = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "machine_learning_lib",
            "table",
            report.run_id,
            "segments",
            "--dimension",
            "Signal",
            "--project",
            str(project.root),
            "--json",
        ],
        cwd=project.root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert {row["label"] for row in json.loads(output.stdout)} == {"any", "high"}
    changed = pd.read_parquet(project.root / "rows.parquet")
    changed.loc[0, "signal"] = 2
    changed.to_parquet(project.root / "rows.parquet", index=False)
    with pytest.raises(ValueError, match="snapshot changed"):
        project.run("sample", task="evaluate", source_run_id=result.run_id, segments_file=review)


@pytest.mark.parametrize("family", ["catboost", "lightgbm", "xgboost"])
def test_optional_worker_and_reload(project, family):
    pytest.importorskip(family)
    rows = snapshot(project)
    name = f"{family}_classifier"
    doc = recipe(name, {"iterations": 5, "depth": 3, "eval_metric": "log_loss"})
    write(project, doc)
    trained = project.run("sample")
    plan = ml.inspect_run(trained.run_id, project=project)["plan"]
    assert plan["pipeline"]["estimator"]["name"] == name
    assert f".{family}.classifier." in plan["components"]["pipeline.estimator.name"]["path"]
    expected = trained.table("predictions")
    assert list(expected) == ["probability.red", "probability.blue", "probability.green"]
    assert set(trained.table("training_history").split) == {"train", "stopping"}
    assert set(trained.table("feature_importance").source_feature) == {"signal", "region"}
    archive = resolve_archive(trained.model_uri, project)
    lock = json.loads(archive.read_bytes("environment.lock"))
    assert lock["extras"] == [family]
    assert set(lock["packages"]) & {"torch", "catboost", "lightgbm", "xgboost"} == {family}
    for isolated in (False, True):
        with project.load(trained.model_uri, isolated=isolated) as loaded:
            result = loaded.predict(rows.loc[expected.index, ["signal", "region"]])
            pd.testing.assert_frame_equal(
                result.probabilities.add_prefix("probability."), expected, check_exact=True
            )


def install_project_fixture(project, fixture, dependency):
    package = fixture.name
    shutil.copytree(
        fixture, project.root / "src" / package, ignore=shutil.ignore_patterns("__pycache__")
    )
    (project.root / "pyproject.toml").write_text(
        '[build-system]\nrequires=["hatchling>=1.27"]\nbuild-backend="hatchling.build"\n'
        f'[project]\nname="{package}"\nversion="1.0.0"\ndependencies=["{dependency}"]\n'
    )
    with (project.root / "mlproject.yaml").open("a") as f:
        f.write(f"components: {{package: {package}}}\n")
    return ml.project(project.root)


def test_composite_reloads_with_only_frozen_assets_and_inputs(project, cache):
    fixture = Path(__file__).parents[1] / "calibration" / "synthetic_ml"
    project = install_project_fixture(project, fixture, "machine-learning-lib")
    rows = snapshot(project)
    frame = rows.reset_index()
    frame["route"] = np.where(frame.id % 2 == 0, "a", "b")
    frame["exposure"] = np.where(frame.id % 2 == 0, 2.0, 1.0)
    frame["actual"] = np.where(frame.region == "A", 1, 4)
    frame.to_parquet(project.root / "rows.parquet", index=False)
    doc = recipe("fixed_score", {}, categorical=False)
    doc["problem"] = "binary"
    doc["dataset"].update(
        label={"condition": "actual > 2", "horizon_days": 1},
        context=["actual", "region"],
        inference_context=["route", "exposure", "region"],
        outcomes=["actual"],
    )
    doc["pipeline"]["calibration"] = {
        "name": "platt",
        "window_days": 4,
        "scope": "by_dimension",
        "dimension": "region",
    }
    doc["pipeline"]["postprocessors"] = [
        {"name": "frozen_forecast"},
        {
            "name": "unit_bias",
            "fit_on": "correction",
            "window_days": 3,
            "parameters": {"group_by": "region", "observed_field": "actual"},
        },
    ]
    doc["trainer"] = {"seed": 101, "strategy": {"optimize": "brier_score"}}
    doc["evaluation"] = {"metrics": [{"name": "brier_score"}]}
    write(project, doc)
    result = project.run("sample")
    expected = result.table("predictions")
    assert {"raw_units", "units", "score", "probability"} <= set(expected)
    assert result.diagnostics["calibration"]["fallback_counts"]["unseen"] == len(expected)
    assert result.diagnostics["postprocessors/1"]["fallback_counts"]["unseen"] == len(expected)
    plan = ml.inspect_run(result.run_id, project=project)["plan"]
    windows = plan["partitions"]["windows"]
    assert windows["calibration"]["last"] < windows["correction"]["first"]
    assert windows["correction"]["last"] < windows["validation"]["first"]
    inputs = frame.set_index("id").loc[expected.index, ["signal", "route", "exposure", "region"]]
    archive = resolve_archive(result.model_uri, project)
    path = archive.manifest["wheel"]["path"]
    wheel = read_wheel(Path(path).name, archive.read_bytes(path), "synthetic_ml")
    python = prepare_environment(archive.read_bytes("environment.lock"), wheel, cache_dir=cache)
    (project.root / "src").rename(project.root / "offline")
    (project.root / "rows.parquet").unlink()
    with project.load(result.model_uri, isolated=True) as model:
        pred = model.predict(inputs[["signal"]], context=inputs.drop(columns="signal"))
        pd.testing.assert_frame_equal(pred.fields, expected, check_exact=True)
    inputs.to_parquet(project.root / "predict.parquet")
    subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            """
import pandas as pd
import machine_learning_lib as ml
import sys
x=pd.read_parquet("predict.parquet")
with ml.load(sys.argv[1]) as model:
    model.predict(x[["signal"]],context=x.drop(columns="signal")).fields.to_parquet("scored.parquet")
""",
            result.model_uri,
        ],
        cwd=project.root,
        check=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(project.root / "scored.parquet"), expected, check_exact=True
    )


def test_global_threshold_is_frozen_when_segments_change(project):
    frame = snapshot(project)
    doc = recipe("logistic_regression", {}, categorical=False)
    doc["problem"] = "binary"
    doc["dataset"]["label"] = {"condition": "outcome == 'blue'", "horizon_days": 1}
    doc["pipeline"]["calibration"] = {"name": "platt", "window_days": 4}
    doc["trainer"] = {
        "seed": 101,
        "strategy": {"optimize": "recall_at_1pct_fpr", "tie_break": ["auc_pr"]},
    }
    doc["evaluation"] = {
        "weight_by": "volume",
        "metrics": [{"name": "recall_at_1pct_fpr", "policy": "nearest"}, {"name": "auc_pr"}],
    }
    write(project, doc)
    original = project.run("sample")
    assert "segments" not in original.artifacts
    predictions = original.table("predictions")
    assert set(predictions) == {"raw_probability", "probability"}
    assert len(frame.loc[predictions.index]) == 12
    threshold = original.table("operating_points").at[0, "threshold"]
    definitions = project.root / "slices.yaml"
    definitions.write_text(
        "segments:\n  Orders:\n    high: 'signal > 0'\n    any: 'signal >= -1'\n"
    )
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "machine_learning_lib",
            "run",
            "sample",
            "--task",
            "evaluate",
            "--source-run-id",
            original.run_id,
            "--segments-file",
            str(definitions),
            "--project",
            str(project.root),
            "--json",
        ],
        cwd=project.root,
        check=True,
        capture_output=True,
        text=True,
    )
    report = project.get_run(json.loads(run.stdout)["run_id"])
    assert report.metrics == original.metrics
    assert (
        ml.inspect_run(report.run_id, project=project)["plan"]["frozen_scoring"]["threshold"]
        == threshold
    )
    points = report.table("segments", dimension="Orders")
    recall = points.loc[points.metric == "recall_at_1pct_fpr"]
    assert set(recall.threshold) == {threshold}
    assert recall.loc[recall.label == "high", "reason"].item() == "no positives"


@pytest.mark.skipif(find_spec("torch") is None, reason="Requires the torch extra")
@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("tabular_mlp", {"hidden": [10], "dropout": 0.0}),
        (
            "ft_transformer",
            {
                "embedding_dim": 8,
                "num_heads": 2,
                "depth": 1,
                "hidden": [8],
                "dropout": 0.0,
                "residual": True,
            },
        ),
    ],
)
def test_torch_uses_training_policy_and_returns_class_matrix(project, name, parameters):
    rows = snapshot(project)
    doc = recipe(name, parameters)
    doc["trainer"].update(
        max_epochs=3,
        patience=2,
        loader={"batch_size": 12, "shuffle": True},
        optimization={"loss": "cross_entropy", "optimizer": {"name": "adamw", "lr": 0.01}},
    )
    write(project, doc)
    trained = project.run("sample")
    history = trained.table("training_history")
    assert set(history.split) == {"train", "stopping"}
    assert history.step.max() <= 3
    expected = trained.table("predictions")
    with project.load(trained.model_uri, isolated=True) as handle:
        prediction = handle.predict(rows.loc[expected.index, ["signal", "region"]])
        pd.testing.assert_frame_equal(
            prediction.probabilities.add_prefix("probability."), expected, check_exact=True
        )


@pytest.mark.skipif(find_spec("torch") is None, reason="Requires the torch extra")
def test_project_network_uses_retained_wheel(project):
    fixture = Path(__file__).parents[1] / "models" / "network_ml"
    project = install_project_fixture(project, fixture, "machine-learning-lib[torch]")
    rows = snapshot(project)
    doc = recipe("sales_net", {"width": 5}, categorical=False)
    doc["problem"] = "binary"
    doc["dataset"]["label"] = {"condition": "outcome == 'blue'", "horizon_days": 1}
    doc["trainer"].update(max_epochs=2, strategy={"optimize": "brier_score"})
    doc["evaluation"] = {"metrics": [{"name": "brier_score"}]}
    write(project, doc)
    trained = project.run("sample")
    expected = trained.table("predictions")
    (project.root / "src").rename(project.root / "offline")
    with project.load(trained.model_uri, isolated=True) as handle:
        prediction = handle.predict(rows.loc[expected.index, ["signal"]])
        pd.testing.assert_frame_equal(prediction.fields, expected, check_exact=True)
    replay = project.run("sample", task="evaluate", source_run_id=trained.run_id)
    assert replay.metrics == trained.metrics

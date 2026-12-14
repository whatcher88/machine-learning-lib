"""Compare the agent workflow with an independently composed Python fit."""

import json
import os
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.evaluation.metrics import (
    binary_log_loss,
    brier_score,
    roc_auc,
)


def cli(root, *args):
    command = [sys.executable, "-I", "-m", "machine_learning_lib", *args, "--json"]
    run = subprocess.run(command, cwd=root, text=True, capture_output=True, check=False)
    assert run.returncode == 0, (run.stdout, run.stderr)
    return json.loads(run.stdout)


def test_visits_cli_and_native_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("catboost")
    root = tmp_path / "visits"
    shutil.copytree(Path(__file__).parents[1] / "fixtures/visits", root)
    monkeypatch.setenv("ML_PROJECT", str(root))
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    catalog = cli(root, "components", "--kind", "estimator")
    assert {"catboost_classifier", "lightgbm_classifier"} <= {e["name"] for e in catalog}
    plan = cli(root, "validate", "visits", "--show-resolved", "--request-id", "shared")
    assert plan["pipeline"]["estimator"]["name"] == "catboost_classifier"
    managed = cli(root, "run", "visits", "--request-id", "shared")
    saved = cli(root, "inspect", managed["run_id"])
    assert saved["plan"]["fingerprints"] == plan["fingerprints"]
    assert saved["plan"]["partitions"]["partitions"]["train"] == list(range(1800))
    assert saved["plan"]["partitions"]["partitions"]["inner_validation"] == list(range(1800, 2200))
    assert saved["plan"]["partitions"]["partitions"]["calibration"] == list(range(2200, 2600))

    rows = pd.read_parquet(root / "visits.parquet").set_index("id")

    def batch(start, stop):
        frame = rows.iloc[start:stop]
        return ml.Batch(frame[["visits", "channel"]], frame.converted)

    validation = batch(2600, 3000)
    pipeline = ml.BinaryPipeline(
        preprocessors=[
            ml.ColumnGroup(["visits"], [ml.Imputer(strategy="median")]),
            ml.ColumnGroup(
                ["channel"], [ml.ConstantImputer(value="unknown"), ml.RareCategories(min_count=6)]
            ),
        ],
        estimator=ml.CatBoostClassifier(
            iterations=150, depth=4, learning_rate=0.08, eval_metric="log_loss"
        ),
        calibrator=ml.Platt(),
        postprocessors=[ml.Threshold(cutoff=0.30)],
    )
    trainer = ml.Trainer(
        seed=42, patience=12, sampler=ml.RandomUnderSampler(minority_to_majority=0.5)
    )
    fit = trainer.fit(
        pipeline, train=batch(0, 1800), stopping=batch(1800, 2200), calibration=batch(2200, 2600)
    )
    evaluator = ml.PipelineEvaluator(
        metrics=[binary_log_loss, roc_auc, brier_score], segments=["channel"]
    )
    report = evaluator.evaluate(fit.pipeline, validation)
    expected = report.predictions.fields
    assert list(expected) == ["raw_probability", "probability", "label"]
    assert expected.index.equals(validation.keys)
    assert expected.label.eq(expected.probability.ge(0.30)).all()
    assert not expected.raw_probability.equals(expected.probability)
    assert fit.pipeline.preprocessors[1].steps[1].state == {"channel": ["partner"]}
    assert "new_channel" not in fit.pipeline.input_schema.vocabularies["channel"]
    assert saved["diagnostics"]["sampling"] == fit.sampling
    assert fit.sampling["output"]["classes"] == {"0": 642, "1": 321}
    assert saved["metrics"] == {f"validation/{k}": v for k, v in report.metrics.items()}
    assert fit.best_iteration == (
        fit.history.query("split == 'stopping'").sort_values("value", kind="stable").iloc[0].step
    )
    project = ml.project(root)
    run = project.get_run(managed["run_id"])
    pd.testing.assert_frame_equal(run.table("predictions"), expected, check_exact=True)
    pd.testing.assert_frame_equal(
        run.table("training_history")[fit.history.columns], fit.history, check_exact=True
    )
    pd.testing.assert_frame_equal(
        run.table("segments")[report.segments.columns], report.segments, check_exact=True
    )
    path = tmp_path / "direct.tar.gz"
    digest = fit.pipeline.save(path)
    restored = ml.load_pipeline(path, trusted_sha256=digest)
    pd.testing.assert_frame_equal(
        fit.pipeline.transform(validation.X), restored.transform(validation.X), check_exact=True
    )
    with project.load(run.model_uri) as loaded:
        assert loaded.input_schema == restored.input_schema
        assert loaded.output_schema == restored.output_schema
        for model in (loaded, restored):
            replay = evaluator.evaluate(model, validation)
            pd.testing.assert_frame_equal(replay.predictions.fields, expected, check_exact=True)
            assert replay.metrics == report.metrics

    # An agent can change the estimator without Python or changing the recorded run.
    template = root / "templates/visits.yaml"
    template.write_text(template.read_text().replace("catboost_classifier", "lightgbm_classifier"))
    if find_spec("lightgbm"):
        changed = cli(root, "validate", "visits", "--show-resolved")
        assert changed["pipeline"]["estimator"]["name"] == "lightgbm_classifier"
        assert changed["fingerprints"]["recipe"] != plan["fingerprints"]["recipe"]
    replay = cli(root, "run", "visits", "--task", "evaluate", "--source-run-id", run.run_id)
    assert replay["metrics"] == saved["metrics"]
    assert replay["model_uri"] is None


def test_core_visits_parity_without_optional_models(tmp_path, monkeypatch):
    import yaml

    root = tmp_path / "visits"
    shutil.copytree(Path(__file__).parents[1] / "fixtures/visits", root)
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    template = root / "templates/visits.yaml"
    doc = yaml.safe_load(template.read_text())
    doc["pipeline"]["estimator"] = {"name": "logistic_regression"}
    doc["pipeline"]["preprocessors"][1]["steps"].append({"name": "ordinal_encoder"})
    del doc["trainer"]["inner_validation_days"]
    template.write_text(yaml.safe_dump(doc))
    project = ml.project(root)
    run = project.run("visits")

    rows = pd.read_parquet(root / "visits.parquet").set_index("id")
    X = rows[["visits", "channel"]]
    y = rows.converted
    pipeline = ml.BinaryPipeline(
        estimator=ml.LogisticRegression(),
        preprocessors=[
            ml.ColumnGroup(["visits"], [ml.Imputer()]),
            ml.ColumnGroup(
                ["channel"],
                [ml.ConstantImputer("unknown"), ml.RareCategories(6), ml.OrdinalEncoder()],
            ),
        ],
        calibrator=ml.Platt(),
        postprocessors=[ml.Threshold(0.30)],
    )
    fit = ml.Trainer(seed=42, sampler=ml.RandomUnderSampler(0.5)).fit(
        pipeline,
        train=ml.Batch(X.iloc[:2200], y.iloc[:2200]),
        calibration=ml.Batch(X.iloc[2200:2600], y.iloc[2200:2600]),
    )
    validation = ml.Batch(X.iloc[2600:3000], y.iloc[2600:3000])
    report = ml.PipelineEvaluator([binary_log_loss, roc_auc, brier_score]).evaluate(
        fit.pipeline, validation
    )
    assert run.metrics == {f"validation/{k}": v for k, v in report.metrics.items()}
    assert run.diagnostics["sampling"] == fit.sampling
    pd.testing.assert_frame_equal(
        run.table("predictions"), report.predictions.fields, check_exact=True
    )
    with project.load(run.model_uri) as loaded:
        assert loaded.input_schema == fit.pipeline.input_schema
        pd.testing.assert_frame_equal(
            loaded.predict(validation.X).fields, report.predictions.fields, check_exact=True
        )

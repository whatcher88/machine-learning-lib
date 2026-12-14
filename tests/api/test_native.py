"""Public Python composition needs only keyed batches, stage objects and fit policy."""

from dataclasses import replace
from hashlib import sha256
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib.contracts import Evaluator
from machine_learning_lib.evaluation.metrics import (
    accuracy,
    binary_log_loss,
    brier_score,
    log_loss,
    mean_absolute_error,
    recall_at_1pct_fpr,
)
from machine_learning_lib.pipeline.calibrators import Platt
from machine_learning_lib.pipeline.estimators.catboost import CatBoostClassifier
from machine_learning_lib.pipeline.estimators.lightgbm import LightGBMClassifier
from machine_learning_lib.pipeline.estimators.sklearn import (
    LinearRegression,
    LogisticRegression,
    RandomForestClassifier,
)
from machine_learning_lib.pipeline.estimators.torch import FTTransformer, TabularMLP
from machine_learning_lib.pipeline.estimators.xgboost import XGBoostClassifier
from machine_learning_lib.pipeline.postprocessors import Threshold, UnitBias
from machine_learning_lib.pipeline.preprocessors import ConstantImputer, Imputer, OrdinalEncoder
from machine_learning_lib.registry import Registry
from machine_learning_lib.training import RandomUnderSampler
from machine_learning_lib.types import TrainerSpec


def mixed(start=0, n=60):
    i = np.arange(start, start + n)
    keys = pd.Index(i[::-1], name="key")
    frame = pd.DataFrame(
        {"x": (i % 7).astype(float), "group": pd.Categorical(np.take(["x", "y", None], i % 3))},
        index=keys,
    )
    frame.loc[keys[::11], "x"] = np.nan
    return ml.Batch(frame, pd.Series((i % 5 == 0).astype(int), index=keys))


def groups():
    return [
        ml.ColumnGroup(columns=["x"], steps=[Imputer()]),
        ml.ColumnGroup(["group"], [ConstantImputer("missing"), OrdinalEncoder()]),
    ]


@pytest.mark.parametrize("configured", [False, True])
def test_copy_and_in_place_are_explicit_for_both_trainer_constructors(configured):
    recipe = ml.BinaryPipeline(estimator=LogisticRegression(), preprocessors=groups())
    policy = TrainerSpec(seed=42, optimize="binary_log_loss", direction="min")
    trainer = ml.Trainer(policy) if configured else ml.Trainer(seed=42)
    first = trainer.fit(recipe, mixed())
    assert recipe.output_schema is None
    assert first.pipeline is not recipe
    second = trainer.fit_in_place(recipe, mixed())
    assert second.pipeline is recipe
    X = mixed(100).X
    pd.testing.assert_frame_equal(first.pipeline.predict(X).fields, recipe.predict(X).fields)


@pytest.mark.parametrize("when", ["before_fit", "after_fit", "after_reload"])
def test_edited_cutoff_survives_save_and_reload(tmp_path, when):
    X = pd.DataFrame({"x": [0.0] * 10})
    batch = ml.Batch(X, pd.Series([1] * 4 + [0] * 6))
    recipe = ml.BinaryPipeline(estimator=LogisticRegression(), postprocessors=[Threshold(0.30)])
    path = tmp_path / "model.tar.gz"
    if when == "before_fit":
        recipe.postprocessors[0].cutoff = 0.50
    model = ml.Trainer().fit(recipe, batch).pipeline
    if when == "after_reload":
        model = ml.load_pipeline(path, trusted_sha256=model.save(path))
    if when != "before_fit":
        assert model.predict(X).fields.label.eq(1).all()
        model.postprocessors[0].cutoff = 0.50
    with pytest.raises(ValueError, match="cutoff"):
        model.postprocessors[0].cutoff = -0.1
    expected = model.predict(X).fields
    assert expected.label.eq(0).all()
    loaded = ml.load_pipeline(path, trusted_sha256=model.save(path))
    assert loaded.postprocessors[0].cutoff == 0.50
    pd.testing.assert_frame_equal(loaded.predict(X).fields, expected, check_exact=True)


def test_repeated_fits_snapshot_each_stage_and_keep_keyed_diagnostics():
    data = mixed()
    prep = Imputer()
    frame = data.X[["x"]].assign(z=data.X.x + 10)
    recipe = ml.BinaryPipeline(
        estimator=LogisticRegression(),
        preprocessors=[ml.ColumnGroup([name], [prep]) for name in ("x", "z")],
    )
    trainer = ml.Trainer(seed=2, sampler=RandomUnderSampler(0.5))
    first = trainer.fit(recipe, train=replace(data, X=frame))
    predictions = first.pipeline.predict(frame)
    second = trainer.fit(recipe, train=replace(data, X=frame + 9))
    assert isinstance(first, ml.FitResult)
    assert recipe.output_schema is None and prep.state is None
    assert first.pipeline.estimator is not second.pipeline.estimator
    assert first.pipeline.preprocessors[0].steps[0].state == {"x": frame.x.median()}
    assert first.pipeline.preprocessors[1].steps[0].state == {"z": frame.z.median()}
    assert second.pipeline.preprocessors[0].steps[0].state == {"x": frame.x.median() + 9}
    assert first.sampling["input"]["rows"] == 60
    assert first.sampling["output"]["rows"] == 36
    assert first.duration_seconds > 0 and first.history is None and first.best_iteration is None
    assert first.diagnostics["training_history"]["status"] == "unavailable"
    pd.testing.assert_frame_equal(predictions.fields, first.pipeline.predict(frame).fields)
    with pytest.raises(RuntimeError, match="fresh"):
        trainer.fit(first.pipeline, train=replace(data, X=frame))


def test_local_components_need_no_catalog_and_cannot_be_saved_as_builtins(tmp_path, monkeypatch):
    assert ml.Evaluator is Evaluator

    class LocalEstimator(LogisticRegression):
        pass

    class LocalStep(ml.Preprocessor):
        def __init__(self, options):
            self.private = options

        def fit(self, X, y):
            self.private["seen"].append(len(X))
            return self

        def transform(self, X):
            return X.fillna(5.0)

    class LocalSampler:
        called = False

        def sample(self, batch, seed):
            assert not self.called and seed == 7 and batch.X.x.notna().all()
            self.called = True
            return ml.Batch(batch.X.iloc[1:], batch.y.iloc[1:])

    class LocalReport(ml.Evaluator):
        requires = frozenset({"probability", "context.cost"})
        produces: ClassVar = {"cost": "min"}

        def evaluate(self, batch, predictions):
            return ml.Report({"cost": (predictions.probability * batch.context.cost).sum()})

    def no_catalog(*args, **kwargs):
        pytest.fail("Direct composition must not look up components")

    options = {"seen": []}
    train = mixed()
    train = replace(train, X=train.X[["x"]])
    validation = mixed(60)
    validation = replace(
        validation, X=validation.X[["x"]], context=pd.DataFrame({"cost": 3}, index=validation.keys)
    )
    with monkeypatch.context() as local:
        local.setattr(Registry, "lookup", no_catalog)
        trainer = ml.Trainer(seed=7, sampler=LocalSampler())
        recipe = ml.BinaryPipeline(
            estimator=LocalEstimator(), preprocessors=[ml.ColumnGroup(["x"], [LocalStep(options)])]
        )
        for _ in range(2):
            result = trainer.fit(recipe, train)
            assert result.pipeline.preprocessors[0].steps[0].private == {"seen": [60]}
            assert result.sampling["output"]["rows"] == 59
        assert options == {"seen": []}
        metric = ml.Metric("average", lambda y, p: p.mean(), input="probability", direction="min")
        evaluator = ml.PipelineEvaluator(
            [metric, LocalReport()], segments={"Visits": {"low": "x < 2", "none": "x > 99"}}
        )
        report = evaluator.evaluate(result.pipeline, validation)
        assert report.metrics["cost"] == pytest.approx(180 * report.metrics["average"])
        assert report.counts == {"rows": 60}
        assert set(report.segments.query("label == 'none'").reason) == {"empty segment"}
    path = tmp_path / "local.tar.gz"
    with pytest.raises(ValueError, match="custom estimator.*managed project"):
        result.pipeline.save(path)
    assert not path.exists()


def test_binary_custom_classes_weights_and_replay(tmp_path):
    def labels(batch):
        return replace(batch, y=batch.y.map({1: "yes", 0: "no"}))

    recipe = ml.BinaryPipeline(
        estimator=LogisticRegression(),
        preprocessors=groups(),
        classes=["yes", "no"],
        positive_class="yes",
        calibrator=Platt(),
        postprocessors=[Threshold(0.3)],
    )
    train, calibration, test = [labels(mixed(i)) for i in (0, 60, 120)]
    with pytest.raises(ValueError, match="disjoint"):
        ml.Trainer().fit(recipe, train, calibration=train)
    fit = ml.Trainer().fit(recipe, train, calibration=calibration)
    weights = pd.Series(np.arange(1, 61), index=test.keys)
    scored = replace(test, sample_weight=weights)
    evaluator = ml.PipelineEvaluator(
        [binary_log_loss, brier_score, recall_at_1pct_fpr], segments=["group"]
    )
    report = evaluator.evaluate(fit.pipeline, scored)
    p = report.predictions.probability
    assert report.predictions.fields.label.eq("yes").equals(p.ge(0.3))
    assert report.metrics["brier_score"] == pytest.approx(
        np.average((test.y.eq("yes") - p) ** 2, weights=weights)
    )
    assert report.segments.threshold.dropna().nunique() == 1
    with pytest.raises(ValueError, match="Scored labels"):
        evaluator.evaluate(fit.pipeline, mixed(120))

    path = tmp_path / "model.tar.gz"
    digest = ml.save_pipeline(fit.pipeline, path)
    assert digest == sha256(path.read_bytes()).hexdigest()
    restored = ml.load_pipeline(path, trusted_sha256=digest)
    assert restored.output_schema == fit.pipeline.output_schema
    pd.testing.assert_frame_equal(
        restored.predict(scored.X).fields, report.predictions.fields, check_exact=True
    )
    with pytest.raises(TypeError, match="trusted_sha256"):
        ml.load_pipeline(path)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        ml.load_pipeline(path, trusted_sha256=digest)


def test_multiclass_and_regression_with_missing_features_and_verified_state(tmp_path):
    train, validation = mixed(), mixed(60)
    classes = ["z", "a", "m"]
    target = pd.Series(classes * 20, index=train.keys)
    classifier = ml.MulticlassPipeline(
        estimator=RandomForestClassifier(n_estimators=4),
        preprocessors=groups(),
        classes=classes,
    )
    fit = ml.Trainer(seed=9).fit(classifier, replace(train, y=target))
    assert set(fit.feature_importance.source_feature) == {"x", "group"}
    scored = replace(validation, y=target.set_axis(validation.keys))
    report = ml.PipelineEvaluator([accuracy, log_loss]).evaluate(fit.pipeline, scored)
    assert report.segments is None and set(report.metrics) == {"accuracy", "log_loss"}
    assert list(report.predictions.probabilities) == classes
    path = tmp_path / "forest.tar.gz"
    digest = fit.pipeline.save(path)
    loaded = ml.load_pipeline(path, trusted_sha256=digest)
    pd.testing.assert_frame_equal(
        report.predictions.probabilities, loaded.predict_proba(validation.X), check_exact=True
    )

    recipe = ml.RegressionPipeline(
        estimator=LinearRegression(),
        preprocessors=groups(),
        units="items",
        postprocessors=[UnitBias(input_field="value", output_field="adjusted")],
    )
    train = replace(train, y=train.X.x.fillna(3.0) + 2)
    correction = mixed(120)
    correction = replace(correction, y=correction.X.x.fillna(3.0) + 4)
    trainer = ml.Trainer()
    with pytest.raises(ValueError, match="disjoint"):
        trainer.fit(recipe, train, correction=train)
    fit = trainer.fit(recipe, train, correction=correction)
    score = ml.PipelineEvaluator([mean_absolute_error], segments=["group"])
    report = score.evaluate(fit.pipeline, validation)
    assert set(report.segments.unit) == {"items"}
    assert set(report.predictions.fields) == {"value", "adjusted"}
    path = tmp_path / "linear.tar.gz"
    loaded = ml.load_pipeline(path, trusted_sha256=fit.pipeline.save(path))
    pd.testing.assert_frame_equal(
        loaded.predict(validation.X).fields, report.predictions.fields, check_exact=True
    )


def test_native_validation():
    with pytest.raises(ValueError, match="problem"):
        ml.BinaryPipeline(estimator=LinearRegression())
    with pytest.raises(ValueError, match="eval_metric"):
        ml.MulticlassPipeline(estimator=CatBoostClassifier(eval_metric="auc"))
    with pytest.raises(ValueError, match="strategy"):
        ml.BinaryPipeline(
            estimator=LogisticRegression(),
            preprocessors=[ml.ColumnGroup(["x"], [Imputer("wrong")])],
        )
    with pytest.raises(ValueError, match="cutoff"):
        Threshold(float("nan"))
    with pytest.raises(ValueError, match="minority"):
        RandomUnderSampler(0)
    with pytest.raises(ValueError, match="patience"):
        ml.Trainer(patience=0)
    with pytest.raises(TypeError, match="Preprocessor"):
        ml.ColumnGroup(["x"], ["imputer"])
    with pytest.raises(ValueError, match="Missing postprocessor"):
        ml.RegressionPipeline(estimator=LinearRegression(), postprocessors=[Threshold()])


@pytest.mark.parametrize(
    "dependency,estimator",
    [
        ("catboost", CatBoostClassifier(iterations=8)),
        ("lightgbm", LightGBMClassifier(iterations=8)),
        ("xgboost", XGBoostClassifier(iterations=8)),
        ("torch", TabularMLP(hidden=[8])),
        ("torch", FTTransformer(embedding_dim=4, num_heads=2, depth=1)),
    ],
)
def test_optional_checkpoint_and_extra_lock(tmp_path, dependency, estimator):
    pytest.importorskip(dependency)
    import json

    from machine_learning_lib.artifacts import verify_archive

    recipe = ml.BinaryPipeline(
        estimator=estimator,
        preprocessors=[ml.ColumnGroup(["x"], [Imputer()])],
    )
    result = ml.Trainer(seed=42, patience=2, max_epochs=4, batch_size=19).fit(
        recipe, mixed(), stopping=mixed(60)
    )
    stopping = result.history.query("split == 'stopping'")
    assert result.best_iteration == stopping.loc[stopping.value.idxmin(), "step"]
    path = tmp_path / "optional.tar.gz"
    digest = result.pipeline.save(path)
    archive = verify_archive(path.read_bytes(), trusted_sha256=digest)
    assert json.loads(archive.read_bytes("environment.lock"))["extras"] == [dependency]
    restored = ml.load_pipeline(path, trusted_sha256=digest)
    X = mixed(120).X
    pd.testing.assert_frame_equal(
        restored.predict(X).fields, result.pipeline.predict(X).fields, check_exact=True
    )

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
    recipe = ml.Pipeline(problem="binary", estimator=LogisticRegression(), preprocessors=groups())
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
    recipe = ml.Pipeline(
        problem="binary", estimator=LogisticRegression(), postprocessors=[Threshold(0.30)]
    )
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
    recipe = ml.Pipeline(
        problem=ml.BinaryClassification(positive_class=1),
        estimator=LogisticRegression(),
        preprocessors=[ml.ColumnGroup([name], [prep]) for name in ("x", "z")],
    )
    trainer = ml.Trainer(seed=2, sampler=RandomUnderSampler(0.5))
    first = trainer.fit(recipe, train_data=replace(data, X=frame))
    predictions = first.pipeline.predict(frame)
    second = trainer.fit(recipe, train_data=replace(data, X=frame + 9))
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
        trainer.fit(first.pipeline, train_data=replace(data, X=frame))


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
        recipe = ml.Pipeline(
            problem=ml.BinaryClassification(positive_class=1),
            estimator=LocalEstimator(),
            preprocessors=[ml.ColumnGroup(["x"], [LocalStep(options)])],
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

    recipe = ml.Pipeline(
        problem=ml.BinaryClassification(positive_class="yes", classes=["yes", "no"]),
        estimator=LogisticRegression(),
        preprocessors=groups(),
        calibrator=Platt(),
        postprocessors=[Threshold(0.3)],
    )
    train, calibration, test = [labels(mixed(i)) for i in (0, 60, 120)]
    with pytest.raises(ValueError, match="disjoint"):
        ml.Trainer().fit(recipe, train, calibration_data=train)
    fit = ml.Trainer().fit(recipe, train, calibration_data=calibration)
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
    assert type(restored) is ml.Pipeline
    assert restored.problem_definition == recipe.problem_definition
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
    classifier = ml.Pipeline(
        problem=ml.MulticlassClassification(classes=classes),
        estimator=RandomForestClassifier(n_estimators=4),
        preprocessors=groups(),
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
    assert type(loaded) is ml.Pipeline
    assert loaded.problem_definition == classifier.problem_definition
    pd.testing.assert_frame_equal(
        report.predictions.probabilities, loaded.predict_proba(validation.X), check_exact=True
    )

    recipe = ml.Pipeline(
        problem=ml.Regression(units="items"),
        estimator=LinearRegression(),
        preprocessors=groups(),
        postprocessors=[UnitBias(input_field="value", output_field="adjusted")],
    )
    train = replace(train, y=train.X.x.fillna(3.0) + 2)
    correction = mixed(120)
    correction = replace(correction, y=correction.X.x.fillna(3.0) + 4)
    trainer = ml.Trainer()
    with pytest.raises(ValueError, match="disjoint"):
        trainer.fit(recipe, train, correction_data=train)
    fit = trainer.fit(recipe, train, correction_data=correction)
    score = ml.PipelineEvaluator([mean_absolute_error], segments=["group"])
    report = score.evaluate(fit.pipeline, validation)
    assert set(report.segments.unit) == {"items"}
    assert set(report.predictions.fields) == {"value", "adjusted"}
    path = tmp_path / "linear.tar.gz"
    loaded = ml.load_pipeline(path, trusted_sha256=fit.pipeline.save(path))
    assert type(loaded) is ml.Pipeline
    assert loaded.problem_definition == recipe.problem_definition
    pd.testing.assert_frame_equal(
        loaded.predict(validation.X).fields, report.predictions.fields, check_exact=True
    )


def test_one_pipeline_with_different_targets_and_one_calibrator(monkeypatch):
    classes = ["yes", "no"]
    binary = ml.BinaryClassification(positive_class="yes", classes=classes)
    classes.reverse()
    assert binary.classes == ("yes", "no")

    estimator = RandomForestClassifier(n_estimators=4)
    recipe = ml.Pipeline(
        problem=binary, estimator=estimator, preprocessors=groups(), calibrator=Platt()
    )
    multiclass = ml.Pipeline(
        problem=ml.MulticlassClassification(classes=[2, 0, 1]),
        estimator=estimator,
        preprocessors=groups(),
    )
    train, held_out = mixed(), mixed(60)
    trainer = ml.Trainer(sampler=RandomUnderSampler(0.5))
    with pytest.raises(TypeError, match="calibration_data.*Batch"):
        trainer.fit(recipe, train_data=train, calibration_data=Platt())
    with pytest.raises(ValueError, match="positive class conflicts"):
        ml.Trainer(positive_class="no").fit(recipe, train_data=train, calibration_data=held_out)
    with pytest.raises(ValueError, match="calibration"):
        trainer.fit(recipe, train_data=train)
    with pytest.raises(ValueError, match="calibration"):
        trainer.fit(multiclass, train_data=train, calibration_data=held_out)

    trained = []
    original = Platt.fit

    def record_fit(self, scores, y, **kwargs):
        trained.append(self)
        assert scores.index.equals(held_out.keys)
        pd.testing.assert_series_equal(y, held_out.y)
        return original(self, scores, y, **kwargs)

    monkeypatch.setattr(Platt, "fit", record_fit)
    labels = {1: "yes", 0: "no"}
    result = trainer.fit(
        recipe,
        train_data=replace(train, y=train.y.map(labels)),
        calibration_data=replace(held_out, y=held_out.y.map(labels)),
    )
    assert result.sampling["output"]["rows"] < len(train.keys)
    assert trained == [result.pipeline.calibrator]
    assert recipe.calibrator.state is None
    other = ml.Trainer().fit(multiclass, train_data=replace(train, y=train.y.index.to_series() % 3))
    assert type(result.pipeline) is type(other.pipeline) is ml.Pipeline
    assert list(other.pipeline.predict(held_out.X).probabilities) == [2, 0, 1]


def test_legacy_constructors_and_batch_keywords_share_the_new_api():
    recipe = ml.BinaryPipeline(
        estimator=LogisticRegression(), preprocessors=groups(), calibrator=Platt()
    )
    assert type(recipe) is ml.Pipeline
    assert recipe.problem_definition == ml.BinaryClassification()
    assert ml.MulticlassPipeline(estimator=RandomForestClassifier()).problem == "multiclass"
    assert ml.RegressionPipeline(
        estimator=LinearRegression(), units="kg"
    ).problem_definition == ml.Regression(units="kg")
    trainer = ml.Trainer()
    old = trainer.fit(recipe, train=mixed(), calibration=mixed(60))
    new = trainer.fit_in_place(recipe, train_data=mixed(), calibration_data=mixed(60))
    X = mixed(120).X
    pd.testing.assert_frame_equal(old.pipeline.predict(X).fields, new.pipeline.predict(X).fields)


@pytest.mark.parametrize("name", ["train", "stopping", "calibration", "correction"])
def test_conflicting_batch_names_fail_before_fit(name):
    recipe = ml.Pipeline(problem="binary", estimator=LogisticRegression())
    conflict = {name: mixed(), f"{name}_data": mixed(60)}
    with pytest.raises(TypeError, match=f"{name}_data"):
        ml.Trainer().fit(recipe, **conflict)


def test_native_validation():
    with pytest.raises(TypeError, match="problem"):
        ml.Pipeline(problem=ml.BinaryClassification, estimator=LogisticRegression())
    with pytest.raises(ValueError, match="Unknown pipeline problem"):
        ml.Pipeline(problem="unknown", estimator=LogisticRegression())
    with pytest.raises(ValueError, match="Calibration"):
        ml.Pipeline(problem=ml.Regression(), estimator=LinearRegression(), calibrator=Platt())

    with pytest.raises(ValueError, match="problem"):
        ml.Pipeline(problem="binary", estimator=LinearRegression())
    with pytest.raises(ValueError, match="eval_metric"):
        ml.Pipeline(problem="multiclass", estimator=CatBoostClassifier(eval_metric="auc"))
    with pytest.raises(ValueError, match="strategy"):
        ml.Pipeline(
            problem=ml.BinaryClassification(positive_class=1),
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
        ml.Pipeline(
            problem="regression", estimator=LinearRegression(), postprocessors=[Threshold()]
        )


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

    recipe = ml.Pipeline(
        problem=ml.BinaryClassification(positive_class=1),
        estimator=estimator,
        preprocessors=[ml.ColumnGroup(["x"], [Imputer()])],
    )
    result = ml.Trainer(seed=42, patience=2, max_epochs=4, batch_size=19).fit(
        recipe, mixed(), stopping_data=mixed(60)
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

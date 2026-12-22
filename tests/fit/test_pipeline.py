import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression as NativeLogisticRegression

from machine_learning_lib import Batch, Postprocessor, Predictions, register
from machine_learning_lib.contracts import Trainer as TrainerContract
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.pipeline.estimators.sklearn import LogisticRegression
from machine_learning_lib.training import FitResult, Trainer
from machine_learning_lib.types import ComponentSpec, Pipeline, PipelineSpec


@pytest.fixture
def transforms(example_project, monkeypatch):
    monkeypatch.syspath_prepend(str(example_project / "src"))
    before = set(sys.modules)
    try:
        from example_ml.postprocessors import ExpectedUnits

        yield {"expected_units": ExpectedUnits}
    finally:
        for name in set(sys.modules) - before:
            if name == "example_ml" or name.startswith("example_ml."):
                sys.modules.pop(name, None)


def test_fit_and_reload(example_request, example_batches, transforms, memory_files):
    evaluator_before = sys.modules.get("example_ml.evaluators")
    train = example_batches["train"]
    X = example_batches["test"].X.iloc[::-1]
    pipeline = build_pipeline(example_request.pipeline, postprocessors=transforms)
    trainer: TrainerContract = Trainer(example_request.trainer)
    fit = trainer.fit(pipeline, train)
    assert isinstance(fit, FitResult)
    pipeline = fit.pipeline

    native = NativeLogisticRegression(C=1.0, random_state=42).fit(train.X, train.y)
    expected = native.predict_proba(X)[:, 1]
    result = pipeline.predict(X)
    pd.testing.assert_index_equal(result.keys, X.index)
    assert result.probability.tolist() == pytest.approx(expected)
    assert result.value.tolist() == pytest.approx(expected * 2)
    pd.testing.assert_series_equal(pipeline.predict_proba(X), result.probability)

    pipeline.save(memory_files)
    restored: Pipeline = load_pipeline(memory_files, postprocessors=transforms)
    pd.testing.assert_frame_equal(result.fields, restored.predict(X).fields, check_exact=True)
    assert sys.modules.get("example_ml.evaluators") is evaluator_before


def test_fresh_fits(example_request, example_batches, transforms):
    first, second = [
        build_pipeline(example_request.pipeline, postprocessors=transforms) for _ in range(2)
    ]
    assert first.estimator is not second.estimator
    assert first.postprocessors[0] is not second.postprocessors[0]
    trainer = Trainer(example_request.trainer)
    train = example_batches["train"]
    X = example_batches["validation"].X
    with pytest.raises(RuntimeError, match="fitted"):
        first.predict(X)
    trainer.fit_in_place(first, train)
    initial = first.predict(X)
    trainer.fit_in_place(second, replace(train, y=1 - train.y))
    assert not second.predict_proba(X).equals(initial.probability)
    pd.testing.assert_frame_equal(first.predict(X).fields, initial.fields)
    with pytest.raises(RuntimeError, match="fresh"):
        trainer.fit_in_place(first, train)


def test_reload_original_logistic_regression_path(example_request, example_batches, memory_files):
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/binary-v1.json").read_text())
    expected = fixture.pop("expected")
    for name, state in fixture.items():
        memory_files.write_bytes(name, json.dumps(state).encode())
    X = example_batches["test"].X
    current = load_pipeline(memory_files).predict_proba(X)
    assert current.tolist() == pytest.approx(expected, abs=1e-12)

    # Only the recorded import path changes. Both loaders must reproduce the same probabilities.
    state = fixture["pipeline.json"]
    state["estimator"]["implementation"] = "machine_learning_lib.sklearn.LogisticRegression"
    memory_files.write_bytes("pipeline.json", json.dumps(state).encode())
    legacy = load_pipeline(memory_files).predict_proba(X)
    pd.testing.assert_series_equal(legacy, current, check_exact=True)

    # An independent fit can round differently across platforms.
    fresh = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    Trainer(example_request.trainer).fit_in_place(fresh, example_batches["train"])
    pd.testing.assert_series_equal(
        fresh.predict_proba(X), current, check_exact=False, rtol=0, atol=1e-12
    )

    class OtherEstimator(LogisticRegression):
        pass

    with pytest.raises(ValueError, match="Unexpected implementation"):
        load_pipeline(memory_files, estimators={"logistic_regression": OtherEstimator})


def test_train_and_inference_boundaries(example_request, example_batches, monkeypatch):
    train = example_batches["train"]
    test = example_batches["test"]
    inference = pd.DataFrame({"factor": [1, 2, 3, 4]}, index=test.keys)
    original_fit = LogisticRegression.fit
    original_predict = LogisticRegression.predict

    def fit(self, batch, *, context):
        assert batch.context is batch.inference_context is None
        assert context.stopping is None
        assert context.schema.names == context.schema.generated_names == ("visits", "price")
        assert context.class_mapping == {0: 0, 1: 1}
        pd.testing.assert_frame_equal(batch.X, train.X)
        pd.testing.assert_series_equal(batch.y, train.y)
        return original_fit(self, batch, context=context)

    def predict(self, batch):
        assert batch.y is batch.sample_weight is batch.context is None
        pd.testing.assert_frame_equal(batch.X, test.X)
        return original_predict(self, batch)

    class Multiply(Postprocessor):
        context_fields = ("factor",)
        requires = frozenset({"probability"})
        produces = frozenset({"value"})

        def transform(self, predictions, context):
            pd.testing.assert_frame_equal(context, inference)
            value = predictions.probability * context.factor
            return Predictions(predictions.fields.assign(value=value))

    monkeypatch.setattr(LogisticRegression, "fit", fit)
    monkeypatch.setattr(LogisticRegression, "predict", predict)
    spec = replace(example_request.pipeline, postprocessors=(ComponentSpec("multiply"),),
                   inference_context=("factor",))
    model = build_pipeline(spec, postprocessors={"multiply": Multiply})
    Trainer(example_request.trainer).fit_in_place(model, train)
    result = model.predict(test.X, context=inference)
    assert result.value.equals(result.probability * inference.factor)
    with pytest.raises(ValueError, match="keys"):
        model.predict(test.X, context=inference.iloc[::-1])


@pytest.mark.parametrize("stage", ["estimator", "postprocessor"])
def test_reject_reordered_predictions(
    stage, example_request, example_batches, transforms, monkeypatch,
):
    model = build_pipeline(example_request.pipeline, postprocessors=transforms)
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    if stage == "estimator":
        predict = model.estimator.predict
        monkeypatch.setattr(
            model.estimator, "predict", lambda b: Predictions(predict(b).fields.iloc[::-1]),
        )
    else:
        transform = model.postprocessors[0].transform
        monkeypatch.setattr(
            model.postprocessors[0], "transform",
            lambda p, c: Predictions(transform(p, c).fields.iloc[::-1]),
        )
    with pytest.raises(ValueError, match="keys"):
        model.predict(example_batches["test"].X)


def test_reject_schema_changes_and_missing_inputs(example_request, example_batches):
    spec = PipelineSpec(example_request.pipeline.estimator)
    model = build_pipeline(spec)
    trainer = Trainer(example_request.trainer)
    train = example_batches["train"]
    with pytest.raises(ValueError, match="target"):
        trainer.fit_in_place(model, Batch(train.X))
    with pytest.raises(ValueError, match="calibration"):
        trainer.fit_in_place(model, train, calibration=example_batches["validation"])
    trainer.fit_in_place(model, train)
    expected = model.predict(train.X).fields
    wider = train.X.assign(units=train.context.units)
    for X in (wider, wider.iloc[:, ::-1]):
        pd.testing.assert_frame_equal(model.predict(X).fields, expected, check_exact=True)
    with pytest.raises(ValueError, match="Missing features"):
        model.predict(wider.iloc[:, 1:])


@pytest.mark.parametrize("positive", [0, "buy"])
def test_first_class_and_weights(positive, example_request, example_batches, memory_files):
    assert register.declaration(LogisticRegression).name == "logistic_regression"
    train = example_batches["train"]
    y = train.y if positive == 0 else train.y.map({1: "buy", 0: "skip"})
    weight = pd.Series([1, 2, 3, 4, 5], index=train.keys)
    spec = PipelineSpec(ComponentSpec("logistic_regression", {"C": 0.25}))
    model = build_pipeline(spec)
    Trainer(example_request.trainer, positive_class=positive).fit_in_place(
        model, replace(train, y=y, sample_weight=weight),
    )
    native = NativeLogisticRegression(C=0.25, random_state=42).fit(train.X, y, sample_weight=weight)
    X = example_batches["test"].X
    assert native.classes_[0] == positive
    expected = native.predict_proba(X)[:, 0]
    assert model.predict_proba(X).tolist() == pytest.approx(expected)
    model.estimator.save(memory_files)
    restored = LogisticRegression.load(memory_files)
    assert restored.C == 0.25
    assert restored.predict(Batch(X)).probability.tolist() == pytest.approx(expected)


def test_missing_diagnostics_leave_usable_predictions(example_request, example_batches):
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    requested = frozenset({"training_history", "feature_importance"})
    trainer = Trainer(example_request.trainer, diagnostics=requested)
    diagnostics = trainer.fit_in_place(model, example_batches["train"])
    assert diagnostics.keys() == requested
    for entry in diagnostics.values():
        assert entry["status"] == "unavailable"
        assert entry["reason"]
    assert model.predict_proba(example_batches["test"].X).between(0, 1).all()


def test_reject_missing_or_overwritten_outputs(
    example_request, example_batches, transforms, monkeypatch,
):
    step = transforms["expected_units"]
    monkeypatch.setattr(step, "requires", {"score"})
    with pytest.raises(ValueError, match="score"):
        build_pipeline(example_request.pipeline, postprocessors=transforms)
    monkeypatch.setattr(step, "requires", {"probability"})
    model = build_pipeline(example_request.pipeline, postprocessors=transforms)
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    X = example_batches["test"].X
    monkeypatch.setattr(step, "transform", lambda self, p, c: p)
    with pytest.raises(ValueError, match="omitted"):
        model.predict(X)

    def overwrite(self, predictions, context):
        predictions.fields["probability"] = 0
        return Predictions(predictions.fields.assign(value=1))

    monkeypatch.setattr(step, "transform", overwrite)
    with pytest.raises(ValueError, match="preserve"):
        model.predict(X)


def test_reject_different_implementation(
    example_request, example_batches, transforms, memory_files,
):
    class OtherTransform(transforms["expected_units"]):
        def __init__(self, **parameters):
            pytest.fail("Should check component identity before construction")

    model = build_pipeline(example_request.pipeline, postprocessors=transforms)
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    model.save(memory_files)
    with pytest.raises(ValueError, match="implementation"):
        load_pipeline(memory_files, postprocessors={"expected_units": OtherTransform})


def test_float32_and_composite_keys(example_request, example_batches, memory_files):
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    train = example_batches["train"]
    Trainer(example_request.trainer).fit_in_place(model, replace(train, X=train.X.astype("float32")))
    X = example_batches["test"].X.astype("float32")
    X.index = pd.MultiIndex.from_arrays([["a", "b", "a", "b"], [2, 2, 1, 1]])
    original = model.predict_proba(X)
    pd.testing.assert_index_equal(original.index, X.index)
    model.save(memory_files)
    restored = load_pipeline(memory_files)
    pd.testing.assert_series_equal(original, restored.predict_proba(X), check_exact=True)


def test_saved_transform_uses_original_parameters(
    example_request, example_batches, transforms, memory_files,
):
    parameters = {"units_per_sale": 3.5}
    spec = replace(
        example_request.pipeline,
        postprocessors=(ComponentSpec("expected_units", parameters),),
    )
    model = build_pipeline(spec, postprocessors=transforms)
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    parameters["units_per_sale"] = 10.0
    model.save(memory_files)
    restored = load_pipeline(memory_files, postprocessors=transforms)
    predictions = restored.predict(example_batches["test"].X)
    assert predictions.value.equals(predictions.probability * 3.5)


def test_reject_incompatible_state(memory_files):
    memory_files.write_bytes("estimator.json", b'{"version": 999}')
    with pytest.raises(ValueError, match="version"):
        LogisticRegression.load(memory_files)

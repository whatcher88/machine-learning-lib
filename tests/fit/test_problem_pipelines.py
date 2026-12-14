import json
from dataclasses import replace

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression as NativeLinearRegression

from machine_learning_lib import Postprocessor, Predictions
from machine_learning_lib.pipeline import (
    BasePipeline,
    BinaryClassification,
    Pipeline,
    Regression,
    build_pipeline,
    load_pipeline,
)
from machine_learning_lib.pipeline.estimators.sklearn import (
    LinearRegression,
    LogisticRegression,
)
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec


def test_problem_dispatch_and_validation():
    binary = PipelineSpec(ComponentSpec("logistic_regression"))
    regression = PipelineSpec(ComponentSpec("linear_regression"))
    classifier, regressor = build_pipeline(binary), build_pipeline(regression)
    assert type(classifier) is type(regressor) is Pipeline
    assert classifier.problem_definition == BinaryClassification()
    assert regressor.problem_definition == Regression()
    for spec, problem in ((binary, "regression"), (regression, "binary")):
        with pytest.raises(ValueError, match=problem):
            build_pipeline(spec, problem=problem)

    class Ambiguous(LinearRegression):
        capabilities = replace(
            LinearRegression.capabilities, problems=frozenset({"binary", "regression"})
        )

    catalog = {"linear_regression": Ambiguous}
    with pytest.raises(ValueError, match="problem"):
        build_pipeline(regression, estimators=catalog)
    with pytest.raises(ValueError, match="probability"):
        build_pipeline(regression, problem="binary", estimators=catalog)
    model = build_pipeline(regression, problem="regression", estimators=catalog)
    assert isinstance(model, BasePipeline)
    assert not hasattr(model, "predict_proba")


def test_regression_with_weights_context_and_postprocessing(
    example_request,
    example_batches,
    memory_files,
    monkeypatch,
):
    class AddOffset(Postprocessor):
        context_fields = ("offset",)
        requires = frozenset({"value"})
        produces = frozenset({"adjusted"})

        def transform(self, predictions, context):
            return Predictions(
                predictions.fields.assign(adjusted=predictions.value + context.offset)
            )

    fit = LinearRegression.fit

    def check_context(self, batch, *, context):
        assert context.problem == "regression"
        assert not context.class_mapping and context.positive_class is None
        assert batch.context is None and batch.inference_context is None
        return fit(self, batch, context=context)

    monkeypatch.setattr(LinearRegression, "fit", check_context)
    spec = PipelineSpec(
        ComponentSpec("linear_regression"),
        (ComponentSpec("offset"),),
        inference_context=("offset",),
        units="items",
        scale="original",
    )
    catalog = {"offset": AddOffset}
    model = build_pipeline(spec, postprocessors=catalog)
    train = example_batches["train"]
    y = pd.Series([-1.5, 0.0, 2.25, 7.5, 4.1], index=train.keys)
    weights = pd.Series([1, 2, 3, 1, 1], index=train.keys)
    Trainer(example_request.trainer).fit_in_place(model, replace(train, y=y, sample_weight=weights))
    X = example_batches["test"].X.iloc[::-1]
    context = pd.DataFrame({"offset": [1, 2, 3, 4]}, index=X.index)
    reference = NativeLinearRegression().fit(train.X, y, sample_weight=weights)
    prediction = model.predict(X, context=context)
    assert prediction.value.tolist() == pytest.approx(reference.predict(X))
    assert prediction.fields.adjusted.equals(prediction.value + context.offset)
    assert prediction.keys.equals(X.index)
    assert isinstance(prediction, Predictions)
    model.save(memory_files)
    restored = load_pipeline(memory_files, postprocessors=catalog)
    assert type(restored) is Pipeline
    assert restored.problem_definition == Regression(units="items")
    assert restored.output_schema.units == "items"
    assert restored.output_schema.scale == "original"
    pd.testing.assert_frame_equal(
        restored.predict(X, context=context).fields,
        prediction.fields,
        check_exact=True,
    )


@pytest.mark.parametrize("invalid", ["oops", float("inf"), None])
def test_invalid_regression_target(invalid, example_batches, example_request):
    train = example_batches["train"]
    model = build_pipeline(PipelineSpec(ComponentSpec("linear_regression")))
    y = pd.Series([1, 2, 3, 4, invalid], index=train.keys)
    with pytest.raises(ValueError, match="target"):
        Trainer(example_request.trainer).fit_in_place(model, replace(train, y=y))


def test_saved_problem_required_and_checked_before_restore(
    example_request,
    example_batches,
    memory_files,
    monkeypatch,
):
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    model.save(memory_files)
    state = json.loads(memory_files.read_bytes("pipeline.json"))
    assert state["problem"] == "binary"
    monkeypatch.setattr(
        LogisticRegression, "load", lambda *_: pytest.fail("loaded incompatible state")
    )
    for problem in ("regression", "unknown", None):
        state["problem"] = problem
        memory_files.members["pipeline.json"] = json.dumps(state).encode()
        with pytest.raises(ValueError, match="problem"):
            load_pipeline(memory_files)
    del state["problem"]
    memory_files.members["pipeline.json"] = json.dumps(state).encode()
    with pytest.raises(ValueError, match="problem"):
        load_pipeline(memory_files)


def test_reject_invalid_class_probabilities(example_request, example_batches, monkeypatch):
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    X = example_batches["test"].X
    monkeypatch.setattr(
        model.estimator,
        "predict",
        lambda batch: Predictions(pd.DataFrame({"probability": 1.5}, index=batch.keys)),
    )
    with pytest.raises(ValueError, match="probability"):
        model.predict(X)


def test_mismatched_estimator_schema(example_request, example_batches, memory_files):
    model = build_pipeline(PipelineSpec(example_request.pipeline.estimator))
    Trainer(example_request.trainer).fit_in_place(model, example_batches["train"])
    model.save(memory_files)
    state = json.loads(memory_files.read_bytes("estimator.json"))
    state["positive_class"] = 0
    memory_files.write_bytes("estimator.json", json.dumps(state).encode())
    with pytest.raises(ValueError, match="schema"):
        load_pipeline(memory_files)

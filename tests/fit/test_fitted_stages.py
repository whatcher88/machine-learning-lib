"""Check row isolation and replay with independently learned prediction stages."""

from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib import (
    Batch,
    Calibrator,
    Estimator,
    LearnedPostprocessor,
    Predictions,
)
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.registry import Entry, Registry
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import (
    Capabilities,
    ComponentSpec,
    PipelineSpec,
    PreprocessorSpec,
)


class Score(Estimator):
    capabilities = Capabilities(frozenset({"binary"}), frozenset({"score"}), 1, stopping=True)

    def fit(self, batch, *, context):
        assert batch.keys.tolist() == ["a", "b", "c", "d"]
        assert context.stopping.keys.tolist() == ["s"]
        assert context.stopping.X.iloc[0, 0] == pytest.approx(2.5)
        assert context.stopping.context is None
        return self

    def predict(self, batch):
        assert batch.context is batch.inference_context is batch.y is None
        return Predictions(pd.DataFrame({"score": batch.X.iloc[:, 0]}, index=batch.keys))

    def save(self, writer):
        writer.write_bytes("score", b"1")

    @classmethod
    def load(cls, reader):
        assert reader.read_bytes("score") == b"1"
        return cls()


class Rate(Calibrator):
    def fit(self, scores, y):
        assert scores.index.tolist() == ["u", "v"]
        self.state = float(y.mean())
        return self

    def transform(self, scores):
        return pd.Series(self.state, index=scores.index)


class Correction(LearnedPostprocessor):
    requires = frozenset({"probability"})
    produces = frozenset({"value"})
    context_fields = ("factor",)
    observed_field = "outcome"

    def fit(self, predictions, observed, context):
        assert predictions.keys.tolist() == ["x", "y"]
        assert predictions.probability.tolist() == [0.5, 0.5]
        self.state = float(observed.mean())
        return self

    def transform(self, predictions, context):
        assert list(context) == ["factor"]
        value = predictions.probability * context.factor + self.state
        return Predictions(predictions.fields.assign(value=value))


class TestCatalog(Registry):
    __test__ = False

    def lookup(self, kind, name):
        custom = {"estimator": Score, "calibrator": Rate, "postprocessor": Correction}
        return Entry(kind, name, custom[kind]) if kind in custom else super().lookup(kind, name)


def rows(ids, values, target):
    keys = list(ids)
    return Batch(
        pd.DataFrame({"price": values}, index=keys),
        pd.Series(target, index=keys),
        context=pd.DataFrame({"outcome": target}, index=keys),
        inference_context=pd.DataFrame({"factor": 2.0, "unused": 3.0}, index=keys),
    )


def test_fitted_stages_disjoint_and_reloaded(example_request, memory_files):
    spec = PipelineSpec(
        ComponentSpec("score"),
        (ComponentSpec("correction"),),
        preprocessors=(PreprocessorSpec(("price",), (ComponentSpec("imputer"),)),),
        calibration=ComponentSpec("rate"),
        inference_context=("factor", "unused"),
    )
    registry = TestCatalog()
    trainer = Trainer(example_request.trainer)
    train = rows("abcd", [1.0, 2.0, 3.0, 4.0], [0, 1, 1, 0])
    stopping = rows("s", [float("nan")], [0])
    calibration = rows("uv", [100.0, 200.0], [0, 1])
    correction = rows("xy", [110.0, 50.0], [0, 1])
    correction.context["outcome"] = [2, 4]
    args = {"stopping": stopping, "calibration": calibration, "correction": correction}
    for key in args:
        with pytest.raises(ValueError, match="disjoint"):
            trainer.fit_in_place(build_pipeline(spec, registry=registry), train, **(args | {key: train}))
    model = build_pipeline(spec, registry=registry)
    trainer.fit_in_place(model, train, **args)
    model.save(memory_files)
    restored = load_pipeline(memory_files, registry=registry)
    assert restored.output_schema.calibrated
    test = rows("z", [2.5], [1])
    for fitted in (model, restored):
        result = fitted.predict(test.X, context=test.inference_context)
        assert result.fields.loc["z"].to_dict() == {"score": 2.5, "probability": 0.5, "value": 4.0}
        with pytest.raises(ValueError, match="context"):
            fitted.predict(test.X)
        with pytest.raises(ValueError, match="context"):
            fitted.predict(test.X, context=test.context)
    restored.calibrator.state = 1.5
    with pytest.raises(ValueError, match="probability"):
        restored.predict(test.X, context=test.inference_context)


def test_sampling_only_affects_estimator(example_request, monkeypatch):
    train = rows("abcdef", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0, 0, 0, 0, 0, 1])
    trainer = Trainer(replace(example_request.trainer, sampling=ComponentSpec("random_under")))
    spec = PipelineSpec(
        example_request.pipeline.estimator,
        preprocessors=(PreprocessorSpec(("price",), (ComponentSpec("imputer"),)),),
    )
    model = build_pipeline(spec)
    with pytest.raises(ValueError, match="weights"):
        trainer.fit_in_place(build_pipeline(spec), replace(train, sample_weight=train.y + 1))
    fit = model.estimator.fit

    def inspect(batch, *, context):
        assert len(batch.keys) == 2
        assert batch.keys.isin(train.keys).all()
        assert train.y.loc[batch.keys].equals(batch.y)
        assert model.preprocessors[0].steps[0].state["price"] == 3.5
        return fit(batch, context=context)

    monkeypatch.setattr(model.estimator, "fit", inspect)
    trainer.fit_in_place(model, train)

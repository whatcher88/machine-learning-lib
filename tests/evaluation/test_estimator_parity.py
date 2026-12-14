"""Compare decisions on actual pipeline outputs with independent sklearn references."""

from dataclasses import replace

import pandas as pd
import pytest
from sklearn import metrics
from sklearn.linear_model import LogisticRegression

from machine_learning_lib.evaluation import evaluate
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.pipeline.estimators.sklearn import SklearnEstimator
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec


class MulticlassLogistic(SklearnEstimator):
    problem = "multiclass"

    def build_estimator(self, context):
        return LogisticRegression(max_iter=500, random_state=context.seed)


def test_fitted_multiclass_metrics_on_reordered_axis(example_request, example_batches):
    train, test = example_batches["train"], example_batches["test"]
    classes = ("mid", "high", "low")
    model = build_pipeline(
        PipelineSpec(ComponentSpec("multiclass"), classes=classes),
        estimators={"multiclass": MulticlassLogistic},
    )
    train = replace(train, y=pd.Series(["low", "mid", "high", "mid", "low"], index=train.keys))
    weights = pd.Series([2, 3, 1, 0], index=test.keys)
    test = replace(
        test, y=pd.Series(["mid", "high", "low", "low"], index=test.keys), sample_weight=weights
    )
    Trainer(example_request.trainer).fit_in_place(model, train)
    predicted = model.predict(test.X)
    assert tuple(predicted.probabilities) == classes
    observed = predicted.probabilities.idxmax(axis=1)
    specs = tuple(ComponentSpec(name) for name in ("accuracy", "log_loss", "macro_f1"))
    report = evaluate(test, predicted, specs, segments=["visits"])
    # sklearn expects lexically ordered columns, unlike the pipeline's declared axis.
    sorted_probabilities = predicted.probabilities.sort_index(axis="columns")
    assert report.scalars == pytest.approx(
        {
            "accuracy": metrics.accuracy_score(test.y, observed, sample_weight=weights),
            "macro_f1": metrics.f1_score(test.y, observed, average="macro", sample_weight=weights),
            "log_loss": metrics.log_loss(test.y, sorted_probabilities, sample_weight=weights),
        }
    )


def test_regression_metrics_survive_reload_and_diagnostic_changes(
    example_request, example_batches, memory_files
):
    train, test = example_batches["train"], example_batches["test"]
    model = build_pipeline(PipelineSpec(ComponentSpec("linear_regression")))
    train = replace(train, y=pd.Series([-1.5, 0, 2.25, 7.5, 4.1], index=train.keys))
    weights = pd.Series([2, 1, 0, 3], index=test.keys)
    test = replace(test, y=test.context.units + 0.25, sample_weight=weights)
    Trainer(example_request.trainer).fit_in_place(model, train)
    predicted = model.predict(test.X)
    scorers = {
        "mae": metrics.mean_absolute_error,
        "mse": metrics.mean_squared_error,
        "rmse": metrics.root_mean_squared_error,
        "mape": metrics.mean_absolute_percentage_error,
        "r2": metrics.r2_score,
    }
    specs = tuple(ComponentSpec(name) for name in scorers)
    expected = {
        name: scorer(test.y, predicted.value, sample_weight=weights)
        for name, scorer in scorers.items()
    }
    report = evaluate(test, predicted, specs, segments=["price"])
    assert report.scalars == pytest.approx(expected)
    model.save(memory_files)
    restored = load_pipeline(memory_files)
    replay = evaluate(
        test, restored.predict(test.X), specs, segments={"Units": {"Plural": "units > 1"}}
    )
    assert replay.scalars == report.scalars
    assert set(replay.tables["segments"].dimension) == {"all", "Units"}

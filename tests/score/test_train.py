from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib import Predictions
from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.evaluation import evaluate
from machine_learning_lib.tasks import LocalTaskContext, run_task
from machine_learning_lib.types import ComponentSpec, TaskOptions


@pytest.fixture
def project(example_project, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(example_project / "src"))
    before = set(sys.modules)
    yield open_project(example_project)
    for module in set(sys.modules) - before:
        if module.split(".")[0] == "example_ml":
            sys.modules.pop(module, None)


def test_fixed_business_score(project, example_batches, example_predictions):
    batch = example_batches["test"]
    scored = (
        project.registry.lookup("postprocessor", "expected_units")
        .create()
        .transform(
            example_predictions,
            None,
        )
    )
    request = project.resolve("example.baseline")
    report = evaluate(batch, scored, request.evaluation, registry=project.registry)
    assert report.scalars == {"units_mae": 0.75}
    assert report.counts == {"rows": 4}
    with pytest.raises(ValueError, match="weights"):
        evaluate(
            replace(batch, sample_weight=batch.y + 1),
            scored,
            request.evaluation,
            registry=project.registry,
        )


def test_weighted_metric(example_batches):
    batch = example_batches["test"]
    batch = replace(batch, sample_weight=pd.Series([3, 1, 0, 0], index=batch.keys))
    preds = Predictions(pd.DataFrame({"value": [0.0, 3.0, 4.0, 2.0]}, index=batch.keys))
    report = evaluate(batch, preds, (ComponentSpec("mae"),))
    assert report.scalars["mae"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="weight"):
        evaluate(replace(batch, sample_weight=-batch.sample_weight), preds, (ComponentSpec("mae"),))


@pytest.mark.parametrize("name", ["example.baseline", "example.regression"])
def test_training_and_frozen_evaluation(project, name):
    request = project.resolve(name)
    dataset = load_dataset(request.dataset)
    request = replace(
        request,
        options=TaskOptions(
            outputs={
                "predictions": True,
                "training_history": "selected",
                "feature_importance": True,
            }
        ),
    )
    ctx = LocalTaskContext(project, request, dataset)
    with pytest.raises(RuntimeError, match="test"):
        ctx.scoring_data("test")
    result = run_task(ctx)
    test = dataset.scoring_data("test")
    predictions = result.model.predict(test.X)
    assert result.metrics["test/units_mae"] == pytest.approx(
        (test.context.units - predictions.value).abs().mean()
    )
    assert result.tables["predictions"].index.equals(test.keys)
    assert result.diagnostics["training_history"]["status"] == "unavailable"
    assert result.diagnostics["feature_importance"]["status"] == "unavailable"
    frozen = replace(request, task="evaluate", options=TaskOptions())
    report = run_task(LocalTaskContext(project, frozen, dataset, predictor=result.model))
    assert report.model is None
    assert report.metrics == result.metrics
    assert "predictions" not in report.tables


def test_binary_metric_respects_a_named_positive_class(example_batches, example_predictions):
    batch = example_batches["test"]
    batch = replace(batch, y=batch.y.map({0: "yes", 1: "no"}))
    scores = evaluate(
        batch, example_predictions, (ComponentSpec("brier_score"),), positive_class="yes"
    )
    assert scores.scalars["brier_score"] == pytest.approx((1 + 0.25**2 + 0.5**2 + 0.75**2) / 4)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("explicit_data", [False, True])
def test_project_trainer_selected_only_for_fit(project, legacy, explicit_data):
    trainers = project.root / "src/example_ml/trainers"
    trainers.mkdir()
    (trainers / "__init__.py").write_text("from .custom import CustomTrainer\n")
    source = """
from machine_learning_lib import register
from machine_learning_lib.training import Trainer

@register.trainer("custom")
class CustomTrainer(Trainer):
    instances = 0
    fits = 0

    def __init__(self, spec, **kwargs):
        super().__init__(spec, **kwargs)
        type(self).instances += 1

    def fit(self, pipeline, train, **kwargs):
        type(self).fits += 1
        return super().fit(pipeline, train, **kwargs)
"""
    if legacy:
        source = source.replace(
            "super().fit(pipeline, train, **kwargs)",
            "dict(super().fit_in_place(pipeline, train, **kwargs))",
        )
    if explicit_data:
        source = source.replace(
            "def fit(self, pipeline, train, **kwargs):",
            "def fit(self, pipeline, train, *, stopping_data, calibration_data, correction_data):"
            "\n        kwargs = dict(stopping_data=stopping_data, calibration_data=calibration_data,"
            " correction_data=correction_data)",
        )
    (trainers / "custom.py").write_text(source)
    with (project.templates / "example.baseline.yaml").open("a") as stream:
        stream.write("trainer: {name: custom}\n")
    plan = project.plan("example.baseline")
    policy = plan.components["trainer.name"].symbol
    assert policy.instances == 0
    dataset = load_dataset(plan.request.dataset)
    result = run_task(LocalTaskContext(project, plan.request, dataset))
    assert policy.fits == policy.instances == 1
    report = run_task(
        LocalTaskContext(
            project, replace(plan.request, task="evaluate"), dataset, predictor=result.model
        )
    )
    assert policy.instances == 1
    assert report.metrics == result.metrics

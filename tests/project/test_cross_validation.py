"""A validation-only pass precedes every selected test pass."""

from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib.config import ConfigError
from machine_learning_lib.data import load_dataset
from machine_learning_lib.tasks import LocalTaskContext, run_task
from machine_learning_lib.tasks.cross_validation import (
    evaluate_folds_on_test,
    fit_cross_validation,
)
from machine_learning_lib.types import TaskOptions


@pytest.mark.parametrize(
    "field, value",
    [
        ("folds", "1"),
        ("folds", "true"),
        ("splitter", "guess"),
        ("gap_days", "-1"),
    ],
)
def test_bad_cv_policy_only_rejected_when_selected(project, field, value):
    path = project.templates / "example.baseline.yaml"
    lines = path.read_text().splitlines()
    path.write_text(
        "\n".join(
            f"    {field}: {value}" if line.startswith(f"    {field}:") else line for line in lines
        )
    )
    assert project.resolve("example.baseline").task == "train"
    with pytest.raises(ConfigError, match=f"tasks.cross_validation.{field}"):
        project.resolve("example.baseline", task="cross_validation")


def test_fit_all_before_accessing_shared_test_and_isolate_models(project, monkeypatch):
    request = project.resolve("example.baseline", task="cross_validation")
    dataset = load_dataset(request.dataset, cv=request.options.parameters)
    ctx = LocalTaskContext(project, request, dataset)
    reads = []
    original = type(dataset).scoring_data

    def watch(self, split):
        reads.append(split)
        return original(self, split)

    monkeypatch.setattr(type(dataset), "scoring_data", watch)
    point = fit_cross_validation(ctx, "all_folds")
    assert reads == []
    first, second = point.folds
    assert first.context.trainer is not second.context.trainer
    assert first.predictor is not second.predictor
    assert first.predictor.estimator is not second.predictor.estimator
    assert first.predictor.postprocessors[0] is not second.predictor.postprocessors[0]
    result = evaluate_folds_on_test(ctx, point)
    assert reads == ["test", "test"]
    assert result.model is None
    assert result.headline.fits == len(dataset.folds)

    reads.clear()
    duplicate = replace(point, folds=(first, first))
    with pytest.raises(ValueError, match="Expected all 2 folds"):
        evaluate_folds_on_test(ctx, duplicate)
    assert not reads
    with pytest.raises(ValueError, match="finite scores for absent"):
        run_task(
            LocalTaskContext(
                project,
                replace(request, trainer=replace(request.trainer, tie_break=("absent",))),
                dataset,
            )
        )
    assert not reads


def test_regression_cv_uses_fresh_preprocessors_and_no_optional_outputs(project):
    req = project.resolve("example.regression")
    cv = {"folds": 3, "splitter": "random"}
    request = replace(req, task="cross_validation", options=TaskOptions(parameters=cv))
    dataset = load_dataset(request.dataset, cv=cv)
    ctx = LocalTaskContext(project, request, dataset)
    selected = fit_cross_validation(ctx, "all_folds")
    assert len({id(f.predictor.preprocessors[0]) for f in selected.folds}) == 3
    result = evaluate_folds_on_test(ctx, selected)
    assert set(result.tables) == {"folds"}
    assert result.headline.fits == 3
    assert result.headline.metric == "units_mae"
    assert result.headline.direction == "min"
    assert result.headline.aggregation == "mean"
    assert result.headline.std == pytest.approx(result.tables["folds"]["test/units_mae"].std())


def test_changing_fold_count_preserves_test_identity(project):
    plan = project.plan("example.baseline", task="cross_validation")

    def identities(folds):
        params = {**plan.request.options.parameters, "folds": folds}
        dataset = load_dataset(plan.request.dataset, cv=params)
        return plan.execution_plan(dataset, package_digest="same")["fingerprints"]

    first, second = identities(2), identities(3)
    assert first["membership"] != second["membership"]
    assert first["scoring"] == second["scoring"]


def test_multiclass_stratification_preserves_order_weights_and_sparse_segments(project):
    path = project.templates / "grade.yaml"
    path.write_text("""extends: base.yaml
model_name: grade
profile: local
problem: multiclass
dataset:
  label: {condition: null, column: grade, classes: [mid, low, high], horizon_days: 0}
  context: [region]
pipeline:
  estimator: {name: random_forest_classifier, parameters: {n_estimators: 5}}
  postprocessors: []
trainer:
  strategy: {optimize: accuracy, direction: max, tie_break: [log_loss]}
evaluation:
  weight_by: volume
  metrics: [{name: accuracy}, {name: log_loss}]
  segments:
    Region: {known: "region == 'west'", empty: "region == 'east'"}
tasks:
  cross_validation:
    folds: 3
    splitter: stratified
    outputs: {predictions: true}
""")
    req = project.resolve("grade", task="cross_validation")
    frame = pd.read_parquet(req.dataset.uri)
    frame["grade"] = (frame.index % 3).map({0: "low", 1: "mid", 2: "high"})
    frame["region"] = "west"
    frame["volume"] = frame.index + 1
    frame.to_parquet(req.dataset.uri, index=False)
    dataset = load_dataset(req.dataset, cv=req.options.parameters)
    result = run_task(LocalTaskContext(project, req, dataset))
    assert result.headline.direction == "max"
    assert result.headline.fits == 3
    assert result.metrics["test/log_loss"] == pytest.approx(
        result.tables["folds"]["test/log_loss"].mean()
    )
    predictions = result.tables["predictions"]
    assert list(predictions.filter(like="probability.")) == [
        "probability.mid",
        "probability.low",
        "probability.high",
    ]
    segments = result.tables["segments"]
    reference = segments[segments.is_reference]
    assert set(reference.rows) == {4}
    assert set(reference.weight) == {11 + 12 + 13 + 14}
    empty = segments[segments.label == "empty"]
    assert set(empty.valid_folds) == {0}
    assert set(empty.status) == {"undefined"}
    assert empty.reason.notna().all()


def test_single_fit_and_frozen_evaluation_use_same_headline_shape(project):
    request = project.resolve("example.baseline")
    data = load_dataset(request.dataset)
    trained = run_task(LocalTaskContext(project, request, data))
    assert trained.headline.best_point == trained.selected_point == "train"
    assert trained.headline.aggregation == "single"
    assert trained.headline.fits == 1
    assert trained.headline.std is None
    assert trained.headline.comparability_key is None
    assert trained.headline.value == trained.metrics["test/units_mae"]
    evaluated = run_task(
        LocalTaskContext(project, replace(request, task="evaluate"), data, predictor=trained.model)
    )
    assert evaluated.headline == replace(trained.headline, best_point="evaluate")
    validation = replace(request, options=TaskOptions(score_on="validation"))
    assert run_task(LocalTaskContext(project, validation, data)).headline is None


def test_partial_segment_preserves_reason_and_one_population(project):
    from machine_learning_lib.tasks.aggregation import summarize_segments

    req = project.resolve("example.baseline", task="cross_validation")
    req = replace(
        req,
        options=replace(req.options, outputs={"segments": True}),
        segments={"Visits": {"every": "visits >= 0"}},
    )
    data = load_dataset(req.dataset, cv=req.options.parameters)
    result = run_task(LocalTaskContext(project, req, data))
    detail = result.tables["fold_segments"]
    first, second = [part.copy() for _, part in detail.groupby("fold")]
    second.loc[~second.is_reference, ["status", "reason"]] = ["undefined", "no observations"]
    second.loc[~second.is_reference, "value"] = float("nan")
    aggregate = summarize_segments([first, second])
    group = aggregate[~aggregate.is_reference].iloc[0]
    assert group["rows"] == group["population_rows"] == 4
    assert group["valid_folds"] == 1
    assert group["status"] == "partial" and group["reason"] == "no observations"
    assert pd.isna(group["std"])
    assert group["value"] == first.loc[~first.is_reference, "value"].item()
    second.loc[~second.is_reference, "rows"] = 3
    with pytest.raises(ValueError, match="membership"):
        summarize_segments([first, second])

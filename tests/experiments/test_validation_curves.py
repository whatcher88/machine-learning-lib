"""Validation evidence is complete before any candidate can reach test rows."""

from copy import deepcopy
from dataclasses import replace
from statistics import mean, stdev

import pytest

from machine_learning_lib.config import ConfigError
from machine_learning_lib.data import FoldDataset
from machine_learning_lib.tasks import LocalTaskContext

CURVE = """extends: example.baseline.yaml
model_name: experiment
profile: local
evaluation:
  metrics: [{name: unit_errors}, {name: binary_log_loss}, {name: recall_at_1pct_fpr}]
  segments:
    Traffic: {visitors: "visits >= 0", absent: "visits < 0"}
tasks:
  cross_validation: {folds: 2, splitter: forward_time, gap_days: 1}
  validation_curves:
    cv: cross_validation
    parameter: pipeline.estimator.parameters.C
    values: [0.1, 1.0, 10.0]
    outputs:
      predictions: true
      training_history: all
      feature_importance: true
"""


@pytest.fixture
def curve(project):
    path = project.templates / "experiment.yaml"
    path.write_text(CURVE)
    return path


def test_curve_preserves_recipe_and_scores_only_business_metric_winner(
    curve, context, run, monkeypatch
):
    ctx = context()
    original = deepcopy(ctx.request)
    events = []
    fit = LocalTaskContext.fit
    scoring = LocalTaskContext.scoring_data

    def train(self, data):
        events.append(
            ("fit", self.request.pipeline.estimator.parameters["C"], data.train.keys.tolist())
        )
        return fit(self, data)

    def test_batch(self, split):
        batch = scoring(self, split)
        events.append((split, self.request.pipeline.estimator.parameters["C"], batch.keys.tolist()))
        return batch

    monkeypatch.setattr(LocalTaskContext, "fit", train)
    monkeypatch.setattr(LocalTaskContext, "scoring_data", test_batch)
    result = run(ctx)
    assert ctx.request == original and curve.read_text() == CURVE
    assert ctx.request.pipeline.estimator.parameters["C"] == 1.0
    assert result.model is None
    points = result.tables["curve"]
    assert points.value.tolist() == [0.1, 1.0, 10.0]
    best = points.loc[points["validation/units_mae"].idxmin()]
    assert best.selected and points.selected.sum() == 1
    assert best.point_id == result.selected_point == result.headline.best_point
    assert [event[0] for event in events] == ["fit"] * 6 + ["test"] * 2
    assert [event[1] for event in events] == [0.1, 0.1, 1, 1, 10, 10, best.value, best.value]
    assert events[0][2] == events[2][2] == events[4][2]
    assert events[1][2] == events[3][2] == events[5][2]
    assert events[6][2] == events[7][2]
    folds = result.tables["folds"]
    assert folds.fold.tolist() == [0, 1] * 3
    for point in points.itertuples():
        rows = folds[folds.point_id == point.point_id]
        assert rows.train_rows.tolist() == [2, 5]
        assert rows.validation_rows.tolist() == [3, 3]
        assert rows["test/units_mae"].notna().eq(point.selected).all()
        assert mean(rows["validation/units_mae"]) == points.loc[point.Index, "validation/units_mae"]
    scores = folds.loc[folds.selected, "test/units_mae"]
    assert result.headline.value == result.metrics["test/units_mae"] == mean(scores)
    assert result.headline.std == stdev(scores)
    assert result.headline.fits == 2 and result.headline.comparability_key is None
    assert result.metrics["validation/units_mae"] == best["validation/units_mae"]
    for table in ("predictions", "segments", "fold_segments", "operating_points"):
        assert set(result.tables[table].point_id) == {best.point_id}
    predictions = result.tables["predictions"]
    for fold in (0, 1):
        assert predictions.xs(fold, level="fold").index.tolist() == events[-1][2]
    segments = result.tables["segments"]
    assert set(segments.population_rows) == {4}
    empty = segments[segments.label == "absent"]
    assert set(empty.valid_folds) == {0} and empty.reason.notna().all()
    assert set(result.tables["operating_points"].fold) == {0, 1}
    assert "training_history" not in result.tables
    assert "feature_importance" not in result.tables
    assert len(result.diagnostics["unselected_folds"]) == 4
    for item in result.diagnostics["unselected_folds"]:
        assert item["training_history"]["reason"] == "Unsupported by estimator"
        assert "feature_importance" not in item
    for item in result.diagnostics["folds"]:
        assert item["feature_importance"]["status"] == "unavailable"


@pytest.mark.parametrize(
    "before, after, error",
    [
        ("cv: cross_validation", "cv: train", "cv"),
        ("[0.1, 1.0, 10.0]", "[]", "values"),
        ("[0.1, 1.0, 10.0]", "[0.1, 0.1]", "values"),
        ("[0.1, 1.0, 10.0]", "[0.1, .nan]", "values"),
        ("[0.1, 1.0, 10.0]", "[0.1, 0]", "C"),
        ("parameters.C", "parameters.unknown", "unknown"),
        ("parameters.C", "parameters.C.name", "parameter"),
        ("pipeline.estimator.parameters.C", "trainer.seed", "parameter"),
        ("predictions: true", "model: true", "model"),
        ("cv: cross_validation", "cv: cross_validation\n    score_on: validation", "score_on"),
    ],
)
def test_invalid_option_only_fails_for_chosen_task(project, curve, before, after, error):
    curve.write_text(CURVE.replace(before, after))
    assert project.resolve("experiment").task == "train"
    with pytest.raises(ConfigError, match=f"tasks.validation_curves.*{error}"):
        project.resolve("experiment", task="validation_curves")


def test_missing_fold_never_reaches_test(curve, context, run, monkeypatch):
    ctx = context()
    monkeypatch.setattr(FoldDataset, "scoring_data", lambda *_: pytest.fail("early test access"))
    broken = replace(ctx._dataset, folds=ctx._dataset.folds[:1])
    with pytest.raises(ValueError, match="Expected all 2 folds"):
        run(LocalTaskContext(ctx.project, ctx.request, broken))


@pytest.mark.parametrize(
    "objective, direction, ties, scores, winner",
    [
        ("units_mae", "min", ["recall_at_1pct_fpr"], [(1, 1), (1 - 1e-15, 0), (2, 1)], 1),
        ("recall_at_1pct_fpr", "max", ["units_mae"], [(0.4, 1), (0.4, 0), (0.5, 2)], 2),
        ("recall_at_1pct_fpr", "max", ["units_mae"], [(1, 2), (1, 1), (1, 1)], 1),
        (
            "units_mae",
            "min",
            ["recall_at_1pct_fpr", "binary_log_loss"],
            [(1, 0, 0), (1, 1, 2), (1, 1, 1)],
            2,
        ),
    ],
)
def test_full_precision_and_declared_directions(
    curve, context, run, monkeypatch, objective, direction, ties, scores, winner
):
    curve.write_text(
        CURVE
        + f"""
trainer:
  strategy: {{optimize: {objective}, direction: {direction}, tie_break: {ties}}}
"""
    )
    evaluate = LocalTaskContext.evaluate

    def controlled(self, batch, predictions, *, include_segments=True):
        report = evaluate(self, batch, predictions, include_segments=include_segments)
        if include_segments:
            return report
        i = [0.1, 1, 10].index(self.request.pipeline.estimator.parameters["C"])
        return replace(report, scalars=dict(zip([objective, *ties], scores[i], strict=True)))

    monkeypatch.setattr(LocalTaskContext, "evaluate", controlled)
    result = run(context())
    assert result.selected_point == f"point_{winner}"
    assert result.headline.direction == direction
    for key, score in zip([objective, *ties], scores[winner], strict=True):
        assert result.metrics[f"validation/{key}"] == score
        assert result.metrics[f"test/{key}"] == mean(result.tables["folds"][f"test/{key}"].dropna())


@pytest.mark.parametrize("split", ["test", "validation"])
def test_incomplete_tie_break_cannot_publish(curve, context, run, monkeypatch, split):
    curve.write_text(
        CURVE
        + """
trainer:
  strategy: {tie_break: [binary_log_loss]}
"""
    )
    evaluate = LocalTaskContext.evaluate
    reads = []

    def missing(self, batch, predictions, *, include_segments=True):
        if include_segments:
            reads.append("test")
        report = evaluate(self, batch, predictions, include_segments=include_segments)
        if (split == "test") == include_segments:
            report.scalars.pop("binary_log_loss")
        return report

    monkeypatch.setattr(LocalTaskContext, "evaluate", missing)
    with pytest.raises(ValueError, match="finite scores for binary_log_loss"):
        run(context())
    assert reads == (["test", "test"] if split == "test" else [])

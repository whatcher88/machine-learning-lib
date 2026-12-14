"""Eliminate source columns without changing folds, scoring context or preprocessing recipes."""

from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec

import pandas as pd
import pytest

from machine_learning_lib.backends.exchange import read_result, write_result
from machine_learning_lib.config import ConfigError
from machine_learning_lib.data import FoldDataset
from machine_learning_lib.tasks import LocalTaskContext

SELECT = """  feature_selection:
    cv: cross_validation
    min_features: 1
    step: 1"""


@pytest.mark.parametrize("problem", ["binary", "regression"])
def test_eliminate_raw_columns_before_preprocessing_and_score_selected_only(
    mixed, context, run, monkeypatch, problem, tmp_path
):
    mixed(
        SELECT
        + """
    outputs:
      feature_importance: {top_k: 1, scope: all}
      predictions: true
""",
        problem=problem,
        extra_trainer='filters: {train: ["noise < 3"]}',
    )
    ctx = context("feature_selection")
    original = deepcopy(ctx.request)
    events = []
    fit = LocalTaskContext.fit
    scoring = LocalTaskContext.scoring_data

    def train(self, data):
        features = self.request.dataset.features
        assert tuple(data.train.X) == features
        assert all(
            group.columns and set(group.columns) <= set(features)
            for group in self.request.pipeline.preprocessors
        )
        events.append(("train", features, data.train.keys))
        return fit(self, data)

    def test_batch(self, split):
        batch = scoring(self, split)
        events.append((split, self.request.dataset.features, batch.keys))
        return batch

    monkeypatch.setattr(LocalTaskContext, "fit", train)
    monkeypatch.setattr(LocalTaskContext, "scoring_data", test_batch)
    result = run(ctx)
    assert ctx.request == original
    assert tuple(ctx._dataset.folds[0].train.X) == original.dataset.features
    assert [e[0] for e in events] == ["train"] * 6 + ["test"] * 2
    path = result.tables["selection"]
    assert path.n_features.tolist() == [3, 2, 1]
    assert list(path.features.iloc[0]) == list(original.dataset.features)
    assert list(path.features.iloc[-1]) == ["signal"]
    for i, features in enumerate(path.features):
        for j in range(2):
            _, columns, keys = events[2 * i + j]
            assert columns == tuple(features)
            assert keys.equals(events[j][2])
    objective = f"validation/{ctx.request.trainer.optimize}"
    best = path[objective].min() if problem == "regression" else path[objective].max()
    winner = path[path.selected].iloc[0]
    assert winner[objective] == best
    assert winner.point_id == result.selected_point
    assert path.selected.sum() == 1
    assert [e[1] for e in events[-2:]] == [tuple(winner.features)] * 2
    assert result.headline.fits == 2 and result.model is None
    assert len(result.tables["feature_importance"]) == 6
    assert set(result.tables["predictions"].point_id) == {winner.point_id}
    assert set(result.tables["segments"].point_id) == {winner.point_id}
    assert "new" in set(result.tables["segments"].label)
    write_result(tmp_path, result)
    restored = read_result(tmp_path)
    assert list(restored.tables["selection"].features.iloc[-1]) == ["signal"]


def test_required_importance_is_private_and_step_stops_at_minimum(mixed, context, run):
    mixed(SELECT.replace("step: 1", "step: 20"))
    result = run(context("feature_selection"))
    assert result.tables["selection"].n_features.tolist() == [3, 1]
    assert "feature_importance" not in result.tables
    assert "predictions" not in result.tables
    assert all("feature_importance" not in fold for fold in result.diagnostics["folds"])


@pytest.mark.parametrize(
    "problem, estimator", [("regression", "linear_regression"), ("binary", "logistic_regression")]
)
def test_estimators_without_native_importance_use_seeded_validation_permutations(
    mixed, context, run, problem, estimator
):
    mixed(SELECT, problem=problem, estimator=estimator, params="")
    ctx = context("feature_selection")
    first = run(ctx)
    second = run(ctx)
    path = first.tables["selection"]
    pd.testing.assert_frame_equal(path, second.tables["selection"])
    assert list(path.features.iloc[-1]) == ["signal"]
    assert first.headline == second.headline
    assert "feature_importance" not in first.tables


def test_selected_subset_preserves_all_segment_inputs(mixed, context, run, monkeypatch):
    mixed(SELECT)
    evaluate = LocalTaskContext.evaluate

    def prefer_small(self, batch, predictions, *, include_segments=True):
        report = evaluate(self, batch, predictions, include_segments=include_segments)
        if include_segments:
            return report
        return replace(
            report, scalars={**report.scalars, "mae": len(self.request.dataset.features)}
        )

    monkeypatch.setattr(LocalTaskContext, "evaluate", prefer_small)
    result = run(context("feature_selection"))
    assert result.tables["selection"].selected.tolist() == [False, False, True]
    assert "new" in set(result.tables["segments"].label)
    for fold in result.diagnostics["folds"]:
        assert fold["model_card"]["inputs"]["names"] == ("signal",)


@pytest.mark.parametrize("replacement", ["min_features: 4", "min_features: true", "step: 0"])
def test_invalid_elimination_settings(mixed, project, replacement):
    mixed(SELECT.replace(replacement.split(":")[0] + ": 1", replacement))
    with pytest.raises(ConfigError, match="tasks.feature_selection"):
        project.resolve("experiment", task="feature_selection")


def test_incomplete_native_evidence_fails_before_test(mixed, context, run, monkeypatch):
    mixed(SELECT)
    fit = LocalTaskContext.fit

    def incomplete(self, data):
        predictor, diagnostics = fit(self, data)
        diagnostics["feature_importance"] = diagnostics["feature_importance"].iloc[1:]
        return predictor, diagnostics

    monkeypatch.setattr(LocalTaskContext, "fit", incomplete)
    monkeypatch.setattr(FoldDataset, "scoring_data", lambda *_: pytest.fail("early test access"))
    with pytest.raises(ValueError, match="importance"):
        run(context("feature_selection"))


@pytest.mark.skipif(find_spec("catboost") is None, reason="optional CatBoost")
def test_inner_stopping_and_calibration_use_each_subset(mixed, context, run):
    path = mixed(
        SELECT,
        problem="binary",
        estimator="catboost_classifier",
        params="iterations: 4",
        extra_trainer="inner_validation_days: 1",
    )
    path.write_text(
        path.read_text().replace(
            "  postprocessors: []",
            "  calibration: {name: platt, window_days: 1}\n  postprocessors: []",
        )
    )
    result = run(context("feature_selection"))
    assert result.headline.fits == 2
    assert result.tables["folds"].train_rows.tolist() == [40, 100] * 3

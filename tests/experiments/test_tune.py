"""A seeded local Optuna study uses the shared validation and scoring path."""

from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from statistics import mean

import pandas as pd
import pytest

from machine_learning_lib.config import ConfigError
from machine_learning_lib.data import FoldDataset
from machine_learning_lib.tasks import LocalTaskContext

pytestmark = pytest.mark.skipif(find_spec("optuna") is None, reason="optional Optuna")

TUNE = """  tune:
    cv: cross_validation
    trials: 4
    search:
      pipeline.estimator.parameters.max_depth: [2, 4]
      pipeline.estimator.parameters.min_samples_leaf: [1, 3]
    outputs:
      predictions: true
      feature_importance: {scope: all, top_k: 1}"""


@pytest.mark.parametrize("problem", ["binary", "regression"])
def test_real_optuna_study_reuses_folds_and_only_tests_winner(
    mixed, context, run, monkeypatch, problem
):
    mixed(TUNE, problem=problem)
    ctx = context("tune")
    original = deepcopy(ctx.request)
    events = []
    evaluate = LocalTaskContext.evaluate

    def watch(self, batch, predictions, *, include_segments=True):
        params = self.request.pipeline.estimator.parameters
        events.append(
            (include_segments, params["max_depth"], params["min_samples_leaf"], batch.keys)
        )
        return evaluate(self, batch, predictions, include_segments=include_segments)

    monkeypatch.setattr(LocalTaskContext, "evaluate", watch)
    result = run(ctx)
    assert ctx.request == original
    trials = result.tables["trials"]
    depth = "pipeline.estimator.parameters.max_depth"
    leaf = "pipeline.estimator.parameters.min_samples_leaf"
    assert trials.point_id.tolist() == [f"trial_{i}" for i in range(4)]
    assert set(zip(trials[depth], trials[leaf])) == {(2, 1), (2, 3), (4, 1), (4, 3)}
    assert [e[0] for e in events] == [False] * 8 + [True] * 2
    for i in range(8):
        assert events[i][-1].equals(events[i % 2][-1])
    order = ["validation/mae", "validation/r2"]
    ascending = [True, False]
    if problem == "binary":
        order = ["validation/roc_auc", "validation/binary_log_loss"]
        ascending = [False, True]
    winner = trials.sort_values(order, ascending=ascending).iloc[0]
    assert winner.point_id == result.selected_point and winner.selected
    assert [e[1:3] for e in events[-2:]] == [(winner[depth], winner[leaf])] * 2
    assert events[-2][-1].equals(events[-1][-1])
    assert result.model is None
    folds = result.tables["folds"]
    objective = f"test/{ctx.request.trainer.optimize}"
    assert folds[objective].notna().equals(folds.selected)
    assert result.headline.value == mean(folds[objective].dropna())
    assert result.headline.fits == 2
    assert set(result.tables["predictions"].point_id) == {winner.point_id}
    assert set(result.tables["segments"].point_id) == {winner.point_id}
    assert len(result.tables["feature_importance"]) == 8
    repeated = run(ctx)
    pd.testing.assert_frame_equal(trials, repeated.tables["trials"])
    assert result.headline == repeated.headline


def test_tied_objectives_use_declared_metric_instead_of_study_default(
    mixed, context, run, monkeypatch
):
    mixed(TUNE)
    evaluate = LocalTaskContext.evaluate
    calls = iter(range(8))

    def tied(self, batch, predictions, *, include_segments=True):
        report = evaluate(self, batch, predictions, include_segments=include_segments)
        if include_segments:
            return report
        return replace(report, scalars={"mae": 1, "r2": next(calls) / 10})

    monkeypatch.setattr(LocalTaskContext, "evaluate", tied)
    result = run(context("tune"))
    assert result.selected_point == "trial_3"
    assert result.metrics["validation/r2"] == pytest.approx(0.65)


def test_invalid_trial_cannot_fall_back_to_previous_best(mixed, context, run, monkeypatch):
    mixed(TUNE)
    evaluate = LocalTaskContext.evaluate
    calls = iter(range(8))

    def incomplete(self, *args, **kwargs):
        report = evaluate(self, *args, **kwargs)
        if next(calls) == 3:
            return replace(report, scalars={"mae": 1, "r2": float("inf")})
        return report

    monkeypatch.setattr(LocalTaskContext, "evaluate", incomplete)
    monkeypatch.setattr(FoldDataset, "scoring_data", lambda *_: pytest.fail("early test access"))
    with pytest.raises(ValueError, match="finite scores for r2"):
        run(context("tune"))


@pytest.mark.parametrize(
    "old, new",
    [
        ("trials: 4", "trials: 0"),
        ("trials: 4", "trials: 5"),
        ("[1, 3]", "[]"),
        ("[1, 3]", "[1, -2]"),
        ("[1, 3]", "[1, 1]"),
        ("[1, 3]", "[true, 2]"),
        ("pipeline.estimator.parameters.max_depth", "dataset.features"),
    ],
)
def test_validate_all_dimensions_and_budget(mixed, project, old, new):
    mixed(TUNE.replace(old, new))
    with pytest.raises(ConfigError, match="tasks.tune"):
        project.resolve("experiment", task="tune")

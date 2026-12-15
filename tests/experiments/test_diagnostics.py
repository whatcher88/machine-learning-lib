"""A population diagnostic cannot produce a model, comparison score or chosen point."""

from dataclasses import replace
from statistics import mean, stdev

import pandas as pd
import pytest

from machine_learning_lib.config import ConfigError
from machine_learning_lib.results import ResultStore
from machine_learning_lib.tasks import LocalTaskContext
from machine_learning_lib.training import Trainer

SHIFT = """  adversarial_validation:
    folds: 3
    log_to_leaderboard: false
    outputs:
      predictions: true
      training_history: true
      feature_importance: {top_k: 1}
"""


def test_drift_uses_feature_only_out_of_fold_predictions(
    mixed, project, context, run, tmp_path, monkeypatch
):
    mixed(SHIFT)
    file = project.root / "data" / "mixed.parquet"
    rows = pd.read_parquet(file)
    rows.loc[rows.id >= 200, "signal"] += 100
    rows.to_parquet(file, index=False)
    ctx = context("adversarial_validation")
    fit = Trainer.fit
    seen = []

    def watch(self, pipeline, train_data, **kwargs):
        assert tuple(train_data.X) == ("signal", "noise", "channel")
        assert train_data.context is train_data.sample_weight is None
        assert (train_data.y == (train_data.keys >= 200)).all()
        seen.append(train_data.keys)
        return fit(self, pipeline, train_data, **kwargs)

    monkeypatch.setattr(Trainer, "fit", watch)
    result = run(ctx)
    assert result.headline is result.selected_point is result.model is None
    assert result.diagnostics["diagnostic"] and len(seen) == 3
    assert result.diagnostics["train_rows"] == 200
    assert result.diagnostics["test_rows"] == 80
    assert "segments" not in result.tables
    assert result.tables["feature_importance"].groupby("fold").size().tolist() == [1, 1, 1]
    assert all(
        entry["training_history"]["status"] == "unavailable"
        for entry in result.diagnostics["folds"]
    )
    predictions = result.tables["predictions"]
    assert predictions.index.is_unique and sorted(predictions.index) == list(range(280))
    for i, keys in enumerate(seen):
        assert keys.intersection(predictions[predictions.fold == i].index).empty
    scores = result.tables["diagnostics"]["validation/roc_auc"]
    assert mean(scores) == result.metrics["validation/roc_auc"] > 0.95
    assert stdev(scores) == result.diagnostics["std"]
    drift = result.tables["drift"].set_index("feature")
    assert drift.loc["signal", "distance"] == 1
    assert drift.loc["channel", "distance"] > 0
    assert drift.loc["channel", "method"] == "total_variation"
    assert drift.loc["noise", "method"] == "ks"
    changed = {role: replace(batch, y=batch.y * -1) for role, batch in ctx._dataset.batches.items()}
    replay = run(LocalTaskContext(project, ctx.request, replace(ctx._dataset, batches=changed)))
    assert result.metrics == replay.metrics
    pd.testing.assert_frame_equal(predictions, replay.tables["predictions"])
    store = ResultStore(tmp_path / "results.duckdb", ctx.request.project_name)
    stored = store.persist("diagnostic", ctx.request, result)
    assert stored.headline is stored.model_uri is None


@pytest.mark.parametrize(
    "old,new",
    [
        ("folds: 3", "folds: 1"),
        ("log_to_leaderboard: false", "log_to_leaderboard: true"),
        ("predictions: true", "segments: true"),
    ],
)
def test_diagnostic_options_are_restricted(mixed, project, old, new):
    mixed(SHIFT.replace(old, new))
    with pytest.raises(ConfigError, match="tasks.adversarial_validation"):
        project.resolve("experiment", task="adversarial_validation")


def test_ordinary_search_has_no_population_access(mixed, context):
    mixed("""  feature_selection: {cv: cross_validation, min_features: 1}""")
    with pytest.raises(RuntimeError, match="diagnostic"):
        context("feature_selection").diagnostic_features()


def test_no_observed_values_has_an_explicit_reason(mixed, project, context, run):
    mixed("  adversarial_validation: {}")
    file = project.root / "data" / "mixed.parquet"
    frame = pd.read_parquet(file)
    frame.loc[frame.id >= 200, "channel"] = None
    frame.to_parquet(file, index=False)
    result = run(context("adversarial_validation"))
    assert set(result.tables) == {"diagnostics", "drift"}
    channel = result.tables["drift"].set_index("feature").loc["channel"]
    assert pd.isna(channel.distance) and channel.reason == "no observed values"
    assert channel.test_missing == 1

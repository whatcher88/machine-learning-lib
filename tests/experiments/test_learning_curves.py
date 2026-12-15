"""Learning curves have a predeclared test point, independent of validation order."""

from dataclasses import replace

import pytest

from machine_learning_lib.config import ConfigError
from machine_learning_lib.data import FoldDataset
from machine_learning_lib.tasks import LocalTaskContext

FRACTIONS = """  learning_curves:
    cv: cross_validation
    fractions: [0.5, 1.0, 0.25]
    report_at: 0.5
    outputs: {predictions: true}"""

WINDOWS = """  time_learning_curves:
    cv: cross_validation
    window_days: [1, 3]
    report_at: 1
    outputs: {predictions: true}"""


@pytest.mark.parametrize(
    "task, yaml, expected",
    [
        ("learning_curves", FRACTIONS, [40, 70, 80, 140, 20, 35]),
        ("time_learning_curves", WINDOWS, [20, 20, 60, 60]),
    ],
)
def test_only_predefined_point_is_scored(mixed, context, run, monkeypatch, task, yaml, expected):
    path = mixed(yaml)
    path.write_text(path.read_text().replace("context: []", "context: []\n  weight_column: weight"))
    ctx = context(task)
    evaluate = LocalTaskContext.evaluate
    fit = LocalTaskContext.fit
    reads = []
    groups = []

    def observe(self, data):
        groups.append(data.train.keys.tolist())
        assert data.train.keys.equals(data.train.sample_weight.index)
        return fit(self, data)

    def prefer_large(self, batch, predictions, *, include_segments=True):
        report = evaluate(self, batch, predictions, include_segments=include_segments)
        if include_segments:
            reads.append(len(groups))
            return report
        return replace(report, scalars={**report.scalars, "mae": 1 / len(groups[-1])})

    monkeypatch.setattr(LocalTaskContext, "fit", observe)
    monkeypatch.setattr(LocalTaskContext, "evaluate", prefer_large)
    result = run(ctx)
    assert [len(rows) for rows in groups] == expected
    assert reads == [len(groups), len(groups)]
    curve = result.tables["curve"]
    assert curve.selected.tolist() == [True] + [False] * (len(curve) - 1)
    assert curve["validation/mae"].idxmin() == 1
    assert result.headline.best_point == curve.iloc[0].point_id
    assert result.tables["folds"].train_rows.tolist() == expected
    assert set(result.tables["predictions"].point_id) == {result.selected_point}
    assert set(result.tables["segments"].point_id) == {result.selected_point}
    for fold in (0, 1):
        full = ctx._dataset.folds[fold].train.keys.tolist()
        if task == "learning_curves":
            assert set(groups[4 + fold]) < set(groups[fold]) < set(groups[2 + fold])
            assert groups[2 + fold] == full
        else:
            assert groups[fold] == full[-20:]
            assert groups[2 + fold] == full[-60:]
    first = groups.copy()
    groups.clear()
    assert run(ctx).headline == result.headline
    assert groups == first


@pytest.mark.parametrize(
    "yaml, task",
    [
        (FRACTIONS.replace("report_at: 0.5", "report_at: 0.6"), "learning_curves"),
        (FRACTIONS.replace("1.0", "1.01"), "learning_curves"),
        (FRACTIONS.replace("1.0", "0.5"), "learning_curves"),
        (WINDOWS.replace("report_at: 1", "report_at: 2"), "time_learning_curves"),
        (WINDOWS.replace("[1, 3]", "[1, 0]"), "time_learning_curves"),
    ],
)
def test_invalid_point_or_size(mixed, project, yaml, task):
    mixed(yaml)
    with pytest.raises(ConfigError, match=task):
        project.resolve("experiment", task=task)


def test_reject_non_temporal_cv(mixed, project):
    path = mixed(WINDOWS)
    path.write_text(path.read_text().replace("forward_time", "random"))
    with pytest.raises(ConfigError, match="forward_time"):
        project.resolve("experiment", task="time_learning_curves")


def test_missing_window_blocks_even_an_earlier_predeclared_point(mixed, context, run, monkeypatch):
    mixed(WINDOWS.replace("[1, 3]", "[1, 5]"))
    ctx = context("time_learning_curves")
    monkeypatch.setattr(FoldDataset, "scoring_data", lambda *_: pytest.fail("early test access"))
    with pytest.raises(ValueError, match="Insufficient"):
        run(ctx)

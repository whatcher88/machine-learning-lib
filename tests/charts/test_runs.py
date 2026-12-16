"""Run charts consume the persisted result contract, without fitting a model."""

from dataclasses import replace
from importlib.util import find_spec

import pandas as pd
import pytest

import machine_learning_lib as ml
from machine_learning_lib import charts
from machine_learning_lib.api.locations import result_store

render = pytest.mark.skipif(find_spec("plotly") is None, reason="charts extra")


@pytest.fixture
def save(example_request, example_project):
    store = result_store(ml.project(example_project))

    def save_run(task, tables, *, selected=None, direction="min", scores=None):
        request = replace(
            example_request,
            task=task,
            trainer=replace(example_request.trainer, direction=direction),
        )
        result = ml.TaskResult(
            metrics=scores or {}, tables=tables, selected_point=selected
        )
        store.persist("saved", request, result)
        return example_project

    return save_run


def candidates():
    return pd.DataFrame(
        {
            "point_id": ["p1", "p0"],
            "fraction": [1.0, 0.75],
            "selected": [True, False],
            "validation/units_mae": [0.363880, 0.359866],
            "std/units_mae": [0.125731, 0.120054],
        }
    )


def folds():
    return pd.DataFrame(
        {
            "point_id": ["p0", "p0", "p1", "p1"],
            "fold": [0, 1, 0, 1],
            "train_rows": [2, 4, 2, 5],
            "validation_rows": [3] * 4,
            "test_rows": [None, None, 4, 4],
            "selected": [False, False, True, True],
            "validation/units_mae": [0.27, 0.45, 0.28, 0.45],
            "test/units_mae": [None, None, 0.46, 0.5],
        }
    )


@render
def test_learning_curve(save):
    project = save(
        "learning_curves",
        {"curve": candidates(), "folds": folds()},
        selected="p1",
        scores={"test/units_mae": 0.479132},
    )
    result = ml.chart(
        "saved", project=project, subtitle="Validation", caption="Test at 100%"
    )
    assert result.metadata["chart"] == "learning_curve"
    assert result.metadata["direction"] == "min"
    assert result.metadata["selected_point"] == "p1"
    assert result.data.query("split=='Test'").fraction.tolist() == [1.0]
    validation, highlight, test = result.figure.data
    assert list(validation.x) == [0.75, 1.0]
    assert list(validation.y) == [0.359866, 0.363880]
    assert list(validation.error_y.array) == [0.120054, 0.125731]
    assert [r[0] for r in validation.customdata] == ["2, 4", "2, 5"]
    assert list(highlight.x) == [1.0]
    assert list(test.y) == [0.479132] and test.marker.symbol == "diamond"
    assert result.figure.layout.title.subtitle.text == "Validation"
    assert "Test at 100%" in result.to_json()
    assert "saved" in result.to_json()
    cv = ml.chart("saved", "cross_validation", project=project)
    assert [t.name for t in cv.figure.data] == ["Validation", "Test"]
    assert len(cv.figure.layout.shapes) == 2
    alt = ml.chart("saved", "cross_validation", point="p0", project=project)
    assert len(alt.figure.data) == 1 and list(alt.figure.data[0].y) == [0.27, 0.45]
    with pytest.raises(ValueError, match="point"):
        ml.chart("saved", "cross_validation", point="unknown", project=project)
    with pytest.raises(ValueError, match="split"):
        ml.chart("saved", color="train_rows", project=project)


@render
def test_preset_uses_base():
    data = pd.DataFrame(
        {
            "fraction": [0.5, 1.0],
            "split": ["Validation"] * 2,
            "score": [3, 2],
            "reported": [False, True],
            "sd": [0.1, 0.2],
            "train_rows": ["2", "4"],
        }
    )
    via_preset = charts.learning_curve(data, metric_label="Error")
    direct = charts.line(
        data,
        x="fraction",
        y="score",
        color="split",
        x_label="Training size",
        x_format="percent",
        y_label="Error",
        title="Learning curve",
        markers=True,
        error_y="sd",
        highlight="reported",
        hover=["train_rows"],
    )
    assert via_preset.to_json() == direct.to_json()
    custom = charts.learning_curve(
        data, metrics=["score", "sd"], title="", subtitle="", caption=""
    )
    assert (
        not custom.figure.layout.title.text
        and len([t for t in custom.figure.data if t.showlegend]) == 2
    )
    assert custom.figure.data[0].error_y.array is None


@render
@pytest.mark.parametrize("direction,best", [("min", [2, 1, 1]), ("max", [2, 2, 2])])
def test_tuning_history(save, direction, best):
    frame = pd.DataFrame(
        {
            "point_id": ["p0", "p1", "p2"],
            "trial": [0, 1, 2],
            "selected": [direction == "max", direction == "min", False],
            "validation/units_mae": [2, 1, 1],
            "validation/second": [6, 8, 3],
            "parameters.depth": [2, 4, 8],
        }
    )
    point = "p0" if direction == "max" else "p1"
    project = save(
        "tune", {"trials": frame, "folds": folds()}, selected=point, direction=direction
    )
    result = ml.chart("saved", project=project)
    running = next(t for t in result.figure.data if t.name == "Best so far")
    assert list(running.y) == best and running.line.shape == "hv"
    other = ml.chart("saved", metric="second", project=project)
    assert "Best so far" not in other.to_json() and "units_mae" in other.to_json()
    assert other.metadata["selected_point"] == point
    assert other.warnings


def test_no_chart_data(save):
    project = save("train", {}, scores={"test/units_mae": 0.479132})
    info = ml.list_charts("saved", project=project)
    assert info["default"] is None and info["reason"] == "no_chart_data"
    assert info["metrics"]["test/units_mae"] == 0.479132
    with pytest.raises(ValueError, match="training_history"):
        ml.chart("saved", "training_history", project=project)


@render
def test_key_exclusion(save):
    data = pd.DataFrame(
        {
            "dimension": ["all", "region", "id"],
            "label": ["all", "West", "private-id"],
            "is_reference": [True, False, False],
            "rows": [8, 4, 1],
            "metric": ["units_mae"] * 3,
            "value": [0.36, 0.42, 0.55],
            "split": ["test"] * 3,
        }
    )
    project = save("evaluate", {"segments": data})
    info = ml.list_charts("saved", project=project)
    assert info["charts"]["segments"]["dimensions"] == ["region"]
    for result in (
        ml.chart("saved", project=project),
        ml.chart(
            "saved",
            "table",
            table="segments",
            kind="bar",
            x="label",
            y="value",
            project=project,
        ),
    ):
        assert "private-id" not in result.to_json()
    with pytest.raises(ValueError, match="dimension"):
        ml.chart("saved", dimension="id", project=project)


@render
def test_inconsistent_selection(save):
    project = save(
        "learning_curves", {"folds": folds(), "curve": candidates()}, selected="p0"
    )
    with pytest.raises(ValueError, match="selected"):
        ml.chart("saved", project=project)


@render
def test_history_and_importance(save):
    history = pd.DataFrame(
        {
            "fold": [1, 1],
            "metric": ["loss"] * 2,
            "split": ["train", "stopping"],
            "step": [1, 1],
            "value": [0.2, 0.4],
        }
    )
    importance = pd.DataFrame(
        {
            "feature": ["b", "a"],
            "rank": [2, 1],
            "value": [-0.1, 0.2],
            "method": ["coefficient"] * 2,
            "scale": ["raw"] * 2,
        }
    )
    project = save(
        "train", {"training_history": history, "feature_importance": importance}
    )
    result = ml.chart("saved", project=project)
    assert result.metadata["chart"] == "training_history"
    assert [t.name for t in result.figure.data] == ["train", "stopping"]
    ranked = ml.chart("saved", "feature_importance", project=project)
    assert list(ranked.figure.data[0].x) == [0.2, -0.1]
    assert ranked.figure.data[0].orientation == "h"


@render
@pytest.mark.parametrize(
    "task,expected,table,fields",
    [
        (
            "validation_curves",
            "validation_curve",
            "curve",
            {"parameter": ["depth", "depth"], "value": ["high", "low"]},
        ),
        (
            "feature_selection",
            "feature_selection",
            "selection",
            {"n_features": [2, 1], "features": [["a", "b"], ["a"]]},
        ),
        (
            "time_learning_curves",
            "time_learning_curve",
            "curve",
            {"window_days": [2, 1]},
        ),
        ("cross_validation", "cross_validation", None, {}),
    ],
)
def test_default_selection(save, task, expected, table, fields):
    tables = {"folds": folds()}
    if table:
        tables[table] = candidates().drop(columns="fraction").assign(**fields)
    project = save(task, tables, selected="p1")
    assert ml.list_charts("saved", project=project)["default"] == expected
    figure = ml.chart("saved", project=project).figure
    if expected == "validation_curve":
        assert (
            figure.data[0].mode == "markers" and figure.layout.xaxis.type == "category"
        )
    if expected == "feature_selection":
        assert list(figure.layout.xaxis.tickvals) == [1, 2]


@render
def test_single_window(save):
    curve = candidates().head(1).assign(window_days=2)
    project = save(
        "time_learning_curves", {"curve": curve, "folds": folds()}, selected="p1"
    )
    result = ml.chart("saved", project=project)
    assert result.figure.data[0].mode == "markers"
    assert list(result.figure.layout.xaxis.tickvals) == [2]
    assert any("test" in w for w in result.warnings)


@render
def test_drift(save):
    drift = pd.DataFrame(
        {
            "feature": ["x", "z"],
            "method": ["ks", "total_variation"],
            "distance": [0.3, None],
            "reason": [None, "no observed values"],
        }
    )
    diagnostics = pd.DataFrame({"validation/roc_auc": [0.6, 0.7]})
    project = save(
        "adversarial_validation",
        {"drift": drift, "diagnostics": diagnostics},
        scores={"validation/roc_auc": 0.65},
    )
    result = ml.chart("saved", project=project)
    assert result.metadata["chart"] == "feature_drift"
    assert result.metadata["direction"] is None and "0.65" in result.to_json()
    assert "no observed values" in result.warnings


@render
def test_preserve_categorical_x_and_aliases():
    data = pd.DataFrame({"period": ["Feb", "Apr"], "value": [1, 2]})
    assert list(charts.line(data, x="period", y="value").figure.data[0].x) == [
        "Feb",
        "Apr",
    ]
    f = data.assign(
        split="Validation", fraction=[0.5, 1.0], score=[1, 2], sd=[0.1, 0.2]
    )
    assert list(
        charts.learning_curve(f, metrics=["score"]).figure.data[0].error_y.array
    ) == [0.1, 0.2]


@render
def test_split_facets_and_mapped_measures():
    frame = pd.DataFrame(
        {
            "fold": [0, 1, 0, 1],
            "split": ["Validation", "Validation", "Test", "Test"],
            "score": [0.1, 0.2, 0.3, 0.4],
            "other": [1, 2, 3, 4],
        }
    )
    chart = charts.cross_validation(frame, facet_col="split", color=None)
    assert len(chart.figure.layout.shapes) == 2
    assert chart.figure.data[1].marker.symbol == "diamond"
    remapped = charts.cross_validation(frame, y="other")
    assert not remapped.figure.layout.shapes
    assert remapped.figure.layout.yaxis.title.text == "other"


@render
def test_null_parameter_is_a_measured_setting(save):
    curve = (
        candidates()
        .drop(columns="fraction")
        .assign(parameter="max_depth", value=[None, 5])
    )
    project = save(
        "validation_curves",
        {"curve": curve, "folds": folds()},
        selected="p1",
        scores={"test/units_mae": 0.4},
    )
    fig = ml.chart("saved", project=project).figure
    assert fig.layout.xaxis.type == "category"
    assert fig.data[0].mode == "markers"
    assert list(fig.data[0].x) == ["(null)", "5"]
    assert list(fig.data[-1].x) == ["(null)"]
    assert "(null)" in fig.layout.annotations[-1].text
    assert "nan" not in fig.layout.annotations[-1].text


@render
def test_unmeasured_selected_metric_keeps_recorded_point(save):
    curve = candidates().assign(**{"validation/optional": [None, 0.1]})
    project = save("learning_curves", {"curve": curve, "folds": folds()}, selected="p1")
    result = ml.chart("saved", project=project, metric="optional")
    caption = result.figure.layout.annotations[-1].text
    assert "100%" in caption and "no validation score" in caption
    assert "ring" not in caption and result.metadata["selected_point"] == "p1"
    assert all(t.name != "Selected" for t in result.figure.data)

"""The public chart API works on frames that have no associated project."""

import json
from itertools import product

import pandas as pd
import pytest

pytest.importorskip("plotly")


@pytest.fixture
def charts():
    from machine_learning_lib import charts

    return charts


@pytest.mark.parametrize("kind", ["line", "scatter", "bar"])
def test_grid_and_legend(charts, kind):
    data = pd.DataFrame(
        product(["A", "B", "C"], range(3), ["Web", "Store"], [2, 1]),
        columns=["region", "category", "channel", "month"],
    ).assign(actual=1, forecast=2)
    opts = {
        "x": "month",
        "metrics": ["actual", "forecast"],
        "color": "channel",
        "facet_col": "region",
        "facet_row": "category",
    }
    figure = charts.create_chart(data, kind, **opts).figure
    assert len(figure.data) == 36
    assert len({trace.xaxis for trace in figure.data}) == 9
    legend = [trace for trace in figure.data if trace.showlegend]
    assert [t.name for t in legend] == [
        "Web · actual",
        "Web · forecast",
        "Store · actual",
        "Store · forecast",
    ]
    assert len({t.legendgroup for t in figure.data}) == 4
    assert legend[0].marker.color == legend[1].marker.color != legend[2].marker.color
    if kind == "line":
        assert list(legend[0].x) == [1, 2]
        assert legend[0].line.dash != legend[1].line.dash
    sparse = data[(data.region != "B") | (data.category != 1)]
    fig = charts.create_chart(sparse, kind, **opts).figure
    assert "xaxis9" in fig.layout and len(fig.data) == 32
    assert all(t.xaxis != "x5" for t in fig.data)


def test_aliases(charts):
    frame = pd.DataFrame(
        {"step": [1, 2], "metric": [2, 3], "value": [8, 9], "unused": [3, 3]}
    )
    saved = frame.copy()
    one = charts.line(frame, x="step", metric="metric")
    assert list(one.figure.data[0].y) == [2, 3]
    assert not one.figure.data[0].showlegend
    for kw in ({"metrics": ["metric", "value"]}, {"y": ["metric", "value"]}):
        result = charts.line(frame, x="step", **kw)
        assert [list(t.y) for t in result.figure.data] == [[2, 3], [8, 9]]
        assert "unused" not in result.data
    pd.testing.assert_frame_equal(saved, frame)


@pytest.mark.parametrize(
    "opts",
    [
        {"metric": "a", "y": "a"},
        {"y": []},
        {"metrics": ["a", "a"]},
        {"y": "missing"},
        {"y": "name"},
        {"y": "a", "color": "missing"},
        {"y": "a", "imaginary": True},
    ],
)
def test_bad_mappings(charts, opts):
    with pytest.raises((ValueError, TypeError)):
        charts.line(pd.DataFrame({"n": [1], "a": [2], "name": ["abc"]}), x="n", **opts)


def test_numeric_color_and_repeated_x(charts):
    rows = pd.DataFrame({"step": [1, 1], "fold": [0, 1], "value": [2, 3]})
    with pytest.raises(ValueError, match="color"):
        charts.line(rows, x="step", y="value")
    plotted = charts.line(rows, x="step", y="value", color="fold")
    assert [t.name for t in plotted.figure.data] == ["0", "1"]
    assert all("markers" in t.mode for t in plotted.figure.data)
    assert len(charts.scatter(rows, x="step", y="value").figure.data[0].x) == 2


def test_eda_distributions_and_ranked_bars(charts):
    data = pd.DataFrame(
        {"name": ["A", "B", "A", "B"], "value": [0, 3, 1, 4], "rank": [2, 1, 1, 2]}
    )
    hist = charts.histogram(data, x="value", color="name", bins=4).figure
    assert list(hist.data[0].x) == list(hist.data[1].x)
    assert list(hist.data[0].width) == [1] * 4
    assert [sum(t.y) for t in hist.data] == [2, 2]
    assert list(charts.box(data, x="name", y="value").figure.data[0].y) == [0, 3, 1, 4]
    bars = charts.bar(
        data.iloc[:2], x="name", y="value", order_by="rank", orientation="horizontal"
    ).figure
    assert list(bars.data[0].y) == ["B", "A"] and bars.data[0].orientation == "h"
    assert bars.layout.yaxis.autorange == "reversed"


def test_figure_text_and_safe_offline_html(charts):
    data = pd.DataFrame({"x": [1, 2], "y": [3, 4], "group": ["North", "South"]})
    result = charts.line(
        data,
        x="x",
        y="y",
        facet_col="group",
        title="Amounts <b>",
        subtitle="By region",
        caption="First line\nSecond line </script>",
    )
    assert "Amounts &lt;b&gt;" in result.figure.layout.title.text
    payload = json.loads(result.to_json())
    assert "By region" in json.dumps(payload["layout"])
    captions = [a for a in result.figure.layout.annotations if "First line" in a.text]
    assert len(captions) == 1 and "<br>" in captions[0].text
    html = result.to_html()
    assert "Plotly.newPlot" in html and '<script src="https://' not in html
    assert "Second line </script>" not in html
    assert len(html) > 1_000_000


def test_multi_measure_boxes_and_all_missing_errors(charts):
    data = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B"],
            "x": [1, 1, 1, 1],
            "a": [1, 2, 3, 4],
            "b": [5, 4, 3, 2],
        }
    )
    boxes = charts.box(data, x="x", color="group", metrics=["a", "b"]).figure.data
    assert boxes[0].marker.color == boxes[1].marker.color
    assert boxes[0].fillcolor != boxes[1].fillcolor
    points = data.iloc[:1].assign(sd=None)
    single = charts.line(points, x="x", y="a", error_y="sd")
    assert single.figure.data[0].error_y.array is None


def test_facet_roles_keep_shared_scale_and_legend(charts):
    data = pd.DataFrame(
        {
            "row": ["A", "B", "C"],
            "col": [0, 1, 2],
            "code": [3, 5, 1],
            "x": [1, 2, 3],
            "value": [0, 2, 8],
        }
    )
    for options in ({"facet_col": "col"}, {"facet_row": "row"}):
        fig = charts.scatter(
            data, x="x", y="value", color="code", color_order=[1, 3, 5], **options
        ).figure
        assert "xaxis3" in fig.layout and "xaxis4" not in fig.layout
        assert sorted(t.name for t in fig.data if t.showlegend) == ["1", "3", "5"]
        assert all(
            axis.title.text in ("", None)
            for axis in fig.select_xaxes()
            if axis.showticklabels is False
        )
        assert all(
            axis.title.text in ("", None)
            for axis in fig.select_yaxes()
            if axis.showticklabels is False
        )


@pytest.mark.parametrize(
    "statistic,expected",
    [(None, [1, 1, 1, 3]), ("sum", [5, 4, 3, 6]), ("mean", [5, 4, 3, 2])],
)
def test_histogram_includes_maxima(charts, statistic, expected):
    frame = pd.DataFrame({"amount": [0, 1, 2, 3, 4, 4], "units": [5, 4, 3, 2, 1, 3]})
    result = charts.histogram(
        frame, x="amount", bins=4, y="units" if statistic else None, statistic=statistic
    )
    trace = result.figure.data[0]
    assert list(trace.y) == expected
    assert list(trace.x) == [0.5, 1.5, 2.5, 3.5]
    assert trace.text[-1] == "[3, 4]"


def test_sparse_facet_axes(charts):
    data = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "y": [5, 10, 15],
            "row": ["A", "B", "C"],
            "col": ["a", "b", "c"],
        }
    )
    result = charts.scatter(data, x="x", y="y", facet_row="row", facet_col="col")
    for suffix in ("", "5", "9"):
        for key in ("xaxis", "yaxis"):
            axis = result.figure.layout[key + suffix]
            assert axis.showticklabels is not False
            assert axis.title.text == key[0]


def test_horizontal_facets_share_the_value_scale(charts):
    data = pd.DataFrame(
        {
            "feature": ["a", "b", "a", "b"],
            "rank": [1, 2, 2, 1],
            "value": [3.0, 2.0, 0.1, 0.5],
            "fold": [0, 0, 1, 1],
        }
    )
    figure = charts.feature_importance(data).figure
    assert figure.layout.xaxis2.matches == "x"
    assert figure.layout.yaxis2.matches is None
    assert list(figure.data[1].y) == ["b", "a"]
    separate = charts.feature_importance(data, shared_yaxis=False)
    assert separate.figure.layout.xaxis2.matches is None


def test_isolated_line_observations_stay_visible(charts):
    data = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [None, 0.1, None, 0.3, 0.4]})
    trace = charts.line(data, x="x", y="y").figure.data[0]
    assert "markers" in trace.mode and list(trace.y) == [None, 0.1, None, 0.3, 0.4]
    only = charts.line(data.iloc[:3], x="x", y="y").figure.data[0]
    assert only.mode == "markers"

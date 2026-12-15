"""Plotly trace construction. All panel and legend decisions belong to the base."""

import pandas as pd

from .style import label


def _values(values):
    return [
        label(v) if isinstance(v, str) else None if pd.isna(v) else v for v in values
    ]


def draw(
    fig,
    slot,
    part,
    kind,
    x,
    y,
    common,
    ink,
    style,
    *,
    options,
    markers,
    step,
    error_y,
    highlight,
    hover,
    horizontal,
    statistic,
    xbins,
):
    from plotly import graph_objects as go

    xs = _values(part[x])
    ys = _values(part[y]) if y else None
    if hover:
        common["customdata"] = list(zip(*(_values(part[k]) for k in hover)))
        details = "".join(
            f"<br>{label(k)}: %{{customdata[{i}]}}" for i, k in enumerate(hover)
        )
        common["hovertemplate"] = (
            "%{x} · %{y}" + details + "<extra>%{fullData.name}</extra>"
        )
    if error_y and part[error_y].notna().any():
        common["error_x" if horizontal else "error_y"] = {
            "type": "data",
            "array": _values(part[error_y]),
            "thickness": 1.3,
            "width": 5,
        }
    if kind in ("line", "scatter"):
        mode = (
            "markers"
            if kind == "scatter" or len(xs) == 1
            else "lines+markers"
            if markers
            else "lines"
        )
        marker = {
            "color": ink,
            "size": 8,
            "symbol": options.get(
                "symbol", ["circle", "diamond", "square", "triangle-up"][style % 4]
            ),
        }
        line = {
            "color": ink,
            "width": 2.5,
            "dash": ["solid", "dash", "dot", "dashdot"][style % 4],
            "shape": "hv" if options.get("step", step) else "linear",
        }
        trace = go.Scatter(
            x=xs,
            y=ys,
            mode=options.get("mode", mode),
            marker=marker,
            line=line,
            **common,
        )
    elif kind == "bar":
        trace = go.Bar(
            x=ys if horizontal else xs,
            y=xs if horizontal else ys,
            orientation="h" if horizontal else "v",
            marker_color=ink,
            marker_pattern_shape=["", "/", "x", "."][style % 4],
            **common,
        )
    elif kind == "histogram":
        trace = go.Histogram(
            x=xs,
            y=ys,
            xbins=xbins,
            histfunc={None: "count", "mean": "avg", "sum": "sum"}[statistic],
            marker_color=ink,
            opacity=0.76,
            marker_pattern_shape=["", "/", "x", "."][style % 4],
            **common,
        )
    else:
        rgb = tuple(bytes.fromhex(ink[1:]))
        opacity = (0.22, 0.64, 0.42, 0.85)[style % 4]
        trace = go.Box(
            x=xs,
            y=ys,
            marker_color=ink,
            line_width=1.6,
            fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{opacity})",
            **common,
        )
    fig.add_trace(trace, **slot)
    if highlight:
        chosen = part.loc[part[highlight].eq(True)]
        if not chosen.empty:
            hx, hy = _values(chosen[x]), _values(chosen[y])
            fig.add_trace(
                go.Scatter(
                    x=hy if horizontal else hx,
                    y=hx if horizontal else hy,
                    mode="markers",
                    name="Selected",
                    showlegend=False,
                    legendgroup=common["legendgroup"],
                    hoverinfo="skip",
                    marker={
                        "symbol": "circle-open",
                        "size": 16,
                        "color": ink,
                        "line_width": 2,
                    },
                ),
                **slot,
            )

"""Map tabular columns to a grid and a shared legend before drawing any marks."""

from functools import partial
from itertools import product

import numpy as np
import pandas as pd

from .primitives import draw
from .result import ChartResult
from .style import finish, label, palette


def measures(y=None, metric=None, metrics=None):
    supplied = [arg for arg in (y, metric, metrics) if arg is not None]
    if not supplied:
        return []
    if len(supplied) != 1:
        raise ValueError("Choose only one of y, metric or metrics")
    value = supplied[0]
    values = [value] if isinstance(value, str) else list(value)
    if (
        not values
        or not all(isinstance(v, str) and v for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("Expected distinct, nonempty measure names")
    return values


def _levels(data, key, order):
    if key is None:
        return [None]
    series = data[key]
    present = list(series.dropna().unique())
    if order is not None:
        preferred = list(order)
        if len(set(preferred)) != len(preferred):
            raise ValueError(f"Duplicate levels in order for {key}")
    elif isinstance(series.dtype, pd.CategoricalDtype) and series.cat.ordered:
        preferred = list(series.cat.categories)
    else:
        preferred = []
    levels = [v for v in preferred if v in present] + [
        v for v in present if v not in preferred
    ]
    if series.isna().any():
        levels.append(None)
    return levels


def _subset(data, key, value):
    if key is None:
        return data
    return data[data[key].isna() if value is None else data[key].eq(value)]


def _name(value):
    return "Missing" if value is None else str(value)


def _bins(values, count):
    if not isinstance(count, int) or not 1 <= count <= 1000:
        raise ValueError("bins must be between 1 and 1000")
    # All panels share the same edges. NumPy includes the maximum in the last bin.
    return np.histogram_bin_edges(values.to_numpy(dtype=float), bins=count)


def create_chart(
    data,
    chart_type,
    *,
    x,
    y=None,
    metric=None,
    metrics=None,
    color=None,
    facet_col=None,
    facet_row=None,
    title=None,
    subtitle=None,
    caption=None,
    x_label=None,
    y_label=None,
    x_format=None,
    y_format=None,
    decimals=None,
    color_order=None,
    facet_col_order=None,
    facet_row_order=None,
    shared_yaxis=True,
    markers=False,
    step=False,
    error_y=None,
    highlight=None,
    hover=(),
    series_options=None,
    style_by=None,
    references=(),
    order_by=None,
    orientation="vertical",
    stacked=False,
    bins=20,
    statistic=None,
    category_x=False,
    observed_ticks=False,
):
    """Draw a standard figure from a DataFrame or records, without modifying the input."""
    try:
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "Install machine-learning-lib[charts] to draw charts"
        ) from exc

    kinds = ("line", "bar", "scatter", "box", "histogram")
    if chart_type not in kinds:
        raise ValueError(f"Expected a chart type from {kinds}")
    if orientation not in ("vertical", "horizontal") or (
        orientation == "horizontal" and chart_type != "bar"
    ):
        raise ValueError("Only bars support horizontal orientation")
    if stacked and chart_type not in ("bar", "histogram"):
        raise ValueError("Stacking requires bars or histograms")
    if (markers or step) and chart_type != "line":
        raise ValueError("markers and step are line options")
    if (highlight or error_y) and chart_type not in ("line", "scatter", "bar"):
        raise ValueError("Highlights and errors require lines, points or bars")
    if facet_col and facet_col == facet_row:
        raise ValueError("Use different columns for facet_row and facet_col")

    ys = measures(y, metric, metrics)
    if chart_type == "histogram":
        if hover:
            raise ValueError(
                "Histograms display bin ranges instead of row-level hover fields"
            )
        if (ys and statistic not in ("sum", "mean")) or (
            not ys and statistic is not None
        ):
            raise ValueError(
                "Omit y for counts or supply y with statistic='sum' or 'mean'"
            )
    elif not ys or statistic is not None:
        raise ValueError(
            "Provide y, metric or metrics. Bin statistics are for histograms only"
        )
    if error_y and len(ys) > 1:
        raise ValueError("One error column requires a single measure")
    if isinstance(hover, str):
        hover = [hover]
    frame = pd.DataFrame(data)
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty table with unique columns")
    fields = [x, *ys, color, facet_row, facet_col, error_y, highlight, order_by, *hover]
    fields = list(dict.fromkeys(c for c in fields if c is not None))
    missing = [c for c in fields if c not in frame]
    if missing:
        raise ValueError(f"Unknown columns {missing}. Available columns: {list(frame)}")
    if style_by and style_by not in (color, facet_row, facet_col):
        raise ValueError("style_by must be a color or facet column")
    frame = frame.loc[:, fields].copy()
    if error_y and frame[error_y].isna().all():
        error_y = None
    numeric = (
        ys + ([error_y] if error_y else []) + ([x] if chart_type == "histogram" else [])
    )
    for key in numeric:
        if (
            not pd.api.types.is_numeric_dtype(frame[key])
            or np.isinf(frame[key].dropna()).any()
        ):
            raise ValueError(
                f"Expected a numeric column with finite observations for {key}"
            )
    if frame[x].isna().any():
        raise ValueError(f"Missing coordinates in {x}")
    if error_y and frame[error_y].dropna().lt(0).any():
        raise ValueError("Error sizes must be nonnegative")
    if (
        chart_type in ("line", "bar")
        and frame.duplicated([k for k in (x, color, facet_col, facet_row) if k]).any()
    ):
        raise ValueError(
            "Duplicate x within a series. Add color, facet by group or summarize first"
        )

    rows = _levels(frame, facet_row, facet_row_order)
    cols = _levels(frame, facet_col, facet_col_order)
    groups = _levels(frame, color, color_order)
    horizontal = orientation == "horizontal"
    fig = make_subplots(
        rows=len(rows),
        cols=len(cols),
        shared_yaxes="all" if shared_yaxis and not horizontal else False,
        shared_xaxes="columns"
        if not horizontal
        else ("all" if shared_yaxis else False),
        horizontal_spacing=0.18 / len(cols),
        vertical_spacing=0.28 / len(rows),
        column_titles=[label(_name(v)) for v in cols] if facet_col else None,
        row_titles=[label(_name(v)) for v in rows] if facet_row else None,
    )
    xbins = _bins(frame[x], bins) if chart_type == "histogram" else None
    if error_y or (ys and frame[ys].isna().any().any()):
        # Pandas nullable numbers must become Plotly gaps, never text or zero.
        for key in numeric:
            if frame[key].isna().any():
                frame[key] = frame[key].astype(float)
    legend = set()
    leftmost, bottommost = {}, {}
    for (ri, rv), (ci, cv) in product(enumerate(rows, 1), enumerate(cols, 1)):
        panel = _subset(_subset(frame, facet_row, rv), facet_col, cv)
        if panel.empty:
            continue
        slot = {"row": ri, "col": ci}
        leftmost.setdefault(ri, ci)
        bottommost[ci] = ri
        for gi, group in enumerate(groups):
            part = _subset(panel, color, group)
            if part.empty:
                continue
            if order_by or (
                chart_type == "line"
                and not category_x
                and (
                    pd.api.types.is_numeric_dtype(part[x])
                    or pd.api.types.is_datetime64_any_dtype(part[x])
                    or isinstance(part[x].dtype, pd.CategoricalDtype)
                )
            ):
                part = part.sort_values(order_by or x, kind="stable")
            for mi, measure in enumerate(ys or [None]):
                key = f"{gi}-{mi}"
                names = ([_name(group)] if color else []) + (
                    [measure] if len(ys) > 1 else []
                )
                name = " · ".join(names) if names else measure or "Count"
                style_key = _name(part[style_by].iloc[0]) if style_by else name
                options = (series_options or {}).get(style_key, {})
                style = mi if color else 0
                ink = palette(gi if color else mi)
                common = {
                    "name": label(name),
                    "legendgroup": key,
                    "legendrank": gi * max(len(ys), 1) + mi,
                    "showlegend": bool(names) and key not in legend,
                }
                legend.add(key)
                draw(
                    fig,
                    slot,
                    part,
                    chart_type,
                    x,
                    measure,
                    common,
                    ink,
                    style,
                    options=options,
                    markers=markers,
                    step=step,
                    error_y=error_y,
                    highlight=highlight,
                    hover=hover,
                    horizontal=horizontal,
                    statistic=statistic,
                    xbins=xbins,
                )
        for ref in references:
            if ref.get("panel") is not None and ref["panel"] not in (rv, cv):
                continue
            fig.add_hline(
                y=ref["value"],
                line_dash="dot",
                line_width=1.3,
                line_color=palette(ref.get("index", 0)),
                annotation_text=label(ref.get("label", "")),
                annotation_bgcolor="rgba(255,255,255,0.93)",
                **slot,
            )
    # Plotly normally hides ticks along shared axes even when the outside
    # panel is empty and therefore has no rendered axis of its own.
    for row, col in leftmost.items():
        fig.update_yaxes(showticklabels=True, row=row, col=col)
    for col, row in bottommost.items():
        fig.update_xaxes(showticklabels=True, row=row, col=col)
    measure_label = ys[0] if len(ys) == 1 else "Value" if ys else "Count"
    width = finish(
        fig,
        len(rows),
        len(cols),
        title,
        subtitle,
        caption,
        x_label or x,
        y_label or measure_label,
        x_format,
        y_format,
        decimals,
        horizontal,
        stacked,
        category_x,
        chart_type,
        len(frame[x].unique()),
    )
    if observed_ticks and frame[x].nunique() <= 12:
        fig.update_xaxes(tickmode="array", tickvals=sorted(frame[x].unique().tolist()))
    return ChartResult(fig, frame, width=width)


line = partial(create_chart, chart_type="line")
bar = partial(create_chart, chart_type="bar")
scatter = partial(create_chart, chart_type="scatter")
histogram = partial(create_chart, chart_type="histogram")
box = partial(create_chart, chart_type="box")

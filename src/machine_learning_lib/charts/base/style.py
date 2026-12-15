"""One visual language for every Plotly primitive and preset."""

import html
from math import ceil
from textwrap import wrap

COLORS = (
    "#176F83",
    "#C25828",
    "#6958A3",
    "#258365",
    "#B04170",
    "#867225",
    "#3353A6",
    "#6D7687",
)
INK = "#1D2F3E"
MUTED = "#506478"


def palette(index):
    return COLORS[index % len(COLORS)]


def label(text):
    return html.escape(str(text), quote=False)


def _lines(text, limit):
    return [
        label(line)
        for paragraph in (text or "").splitlines()
        for line in wrap(paragraph, limit)
    ]


def _format(value, decimals):
    if value is None and decimals is None:
        return None
    if value not in (None, "number", "percent"):
        raise ValueError("Use number or percent formatting")
    precision = decimals if decimals is not None else 0 if value == "percent" else 3
    return f".{precision}%" if value == "percent" else f",.{precision}f"


def finish(
    fig,
    nrows,
    ncols,
    title,
    subtitle,
    caption,
    x_label,
    y_label,
    x_format,
    y_format,
    decimals,
    horizontal,
    stacked,
    category_x,
    kind,
    nlevels,
):
    width = max(820, ncols * 335 + 90)
    titles = _lines(title, (width - 90) // 14)
    subtitles = _lines(subtitle, (width - 90) // 9)
    notes = _lines(caption, (width - 90) // 8)
    legend_size = sum(56 + len(t.name) * 8 for t in fig.data if t.showlegend)
    legend_height = ceil(legend_size / (width - 150)) * 28
    header = 32 * len(titles) + 21 * len(subtitles)
    top = header + (51 if fig.layout.annotations else 33)
    bottom = 76 + legend_height + (22 + 18 * len(notes) if notes else 0)
    panel_height = max(260, 29 * nlevels if horizontal else 0, 325 if nrows == 1 else 0)
    height = panel_height * nrows + top + bottom
    fig.update_layout(
        template="plotly_white",
        height=height,
        autosize=True,
        margin={"l": 80, "r": 50, "t": top, "b": bottom},
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        plot_bgcolor="white",
        paper_bgcolor="white",
        title={
            "text": "<br>".join(titles),
            "x": 0.035,
            "xanchor": "left",
            "y": 1 - 14 / height,
            "yanchor": "top",
            "font": {"size": 21, "weight": 600},
            "subtitle": {
                "text": "<br>".join(subtitles),
                "font": {"color": MUTED, "size": 14},
            },
        },
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": 0,
            "yanchor": "top",
            "yref": "paper",
            "traceorder": "normal",
            "groupclick": "togglegroup",
            "font_size": 12,
        },
        barmode="stack" if stacked else "overlay" if kind == "histogram" else "group",
        boxmode="group",
        hoverlabel={"font_size": 13},
        hovermode="closest",
    )
    # Anchor the legend below tick and axis titles even on a narrow plot.
    plot_height = height - top - bottom
    fig.update_layout(legend_y=-67 / plot_height)
    if notes:
        fig.add_annotation(
            text="<br>".join(notes),
            xref="paper",
            yref="paper",
            x=0,
            y=0,
            yshift=-(75 + legend_height),
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            font={"color": MUTED, "size": 12},
        )
    xopts = {
        "title_text": label(x_label),
        "showgrid": False,
        "tickformat": _format(x_format, None),
    }
    yopts = {
        "title_text": label(y_label),
        "gridcolor": "#E3E9ED",
        "tickformat": _format(y_format, decimals),
    }
    if category_x or horizontal:
        xopts["type"] = "category"
    if horizontal:
        xopts["autorange"] = "reversed"
        xopts, yopts = yopts, xopts
    for update, opts in ((fig.update_xaxes, xopts), (fig.update_yaxes, yopts)):
        update(
            **opts,
            automargin=True,
            zerolinecolor="#BCC8D1",
            tickfont_color=MUTED,
            title_font_size=13,
        )
    for axis in (*fig.select_xaxes(), *fig.select_yaxes()):
        if axis.showticklabels is False:
            axis.title.text = None
    return width

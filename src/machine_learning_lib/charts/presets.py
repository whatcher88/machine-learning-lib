"""Named views are column mappings and options for the standard charts."""

import pandas as pd

from . import base
from .base.core import measures


def _plot(draw, data, options, **defaults):
    ys = measures(options.get("y"), options.get("metric"), options.get("metrics"))
    if ys and ys != [defaults["y"]]:
        for key in ("error_y", "references", "y_label", "highlight"):
            defaults.pop(key, None)
    if ys:
        defaults.pop("y")
    if "x" in options and options["x"] != defaults.get("x"):
        defaults.pop("x_label", None)
        defaults.pop("x_format", None)
        defaults.pop("observed_ticks", None)
    params = defaults | options
    if "hover" in defaults and "hover" not in options:
        params["hover"] = [field for field in defaults["hover"] if field in data]
    groups = [params.get(k) for k in ("color", "facet_col", "facet_row")]
    if (
        defaults.get("color") == "split"
        and data.split.nunique() > 1
        and "split" not in groups
    ):
        raise ValueError("Keep split in color or a facet to separate the series")
    if defaults.get("color") == "split" and "split" in groups:
        params.setdefault("style_by", "split")
    return draw(data, **params)


def _curve(
    data, options, *, title, x, label, metric_label="Score", categorical=False, extra=()
):
    return _plot(
        base.scatter if categorical else base.line,
        data,
        options,
        title=title,
        x=x,
        x_label=label,
        x_format="percent" if x == "fraction" else None,
        y="score",
        y_label=metric_label,
        color="split",
        category_x=categorical,
        observed_ticks=x in {"window_days", "n_features", "trial"},
        markers=not categorical,
        error_y="sd" if "sd" in data else None,
        highlight="reported" if "reported" in data else None,
        hover=["train_rows", *extra],
        series_options={
            "Test": {"mode": "markers", "symbol": "diamond"},
            "Best so far": {"mode": "lines", "step": True},
        },
    )


def learning_curve(points, *, metric_label="Score", **options):
    """Training fraction versus validation score, with a separately scored test point."""
    return _curve(
        points,
        options,
        title="Learning curve",
        x="fraction",
        label="Training size",
        metric_label=metric_label,
    )


def time_learning_curve(points, *, metric_label="Score", **options):
    return _curve(
        points,
        options,
        title="Time learning curve",
        x="window_days",
        label="Training window (days)",
        metric_label=metric_label,
    )


def parameter_label(value):
    if pd.isna(value):
        return "(null)"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def validation_curve(points, *, metric_label="Score", **options):
    # A null hyperparameter (e.g. unlimited depth) is a valid setting.
    if points.value.isna().any():
        points = points.assign(value=points.value.map(parameter_label))
    label = points.parameter.iloc[0] if "parameter" in points else "Parameter value"
    categorical = not pd.api.types.is_numeric_dtype(
        points.value
    ) or pd.api.types.is_bool_dtype(points.value)
    return _curve(
        points,
        options,
        title="Validation curve",
        x="value",
        label=label,
        metric_label=metric_label,
        categorical=categorical,
    )


def feature_selection(points, *, metric_label="Score", **options):
    return _curve(
        points,
        options,
        title="Feature selection",
        x="n_features",
        label="Features retained",
        metric_label=metric_label,
        extra=["features"],
    )


def tuning_history(points, *, metric_label="Score", **options):
    return _curve(
        points,
        options,
        title="Tuning history",
        x="trial",
        label="Trial",
        metric_label=metric_label,
        extra=["parameters"],
    )


def cross_validation(folds, *, metric_label="Score", **options):
    means = folds.groupby("split", sort=False).score.mean().dropna()
    split_panels = "split" in (options.get("facet_row"), options.get("facet_col"))
    refs = [
        {
            "value": value,
            "label": f"{split} mean {value:.4g}",
            "index": i,
            "panel": split if split_panels else None,
        }
        for i, (split, value) in enumerate(means.items())
    ]
    return _plot(
        base.scatter,
        folds,
        options,
        title="Cross-validation",
        x="fold",
        x_label="Fold",
        category_x=True,
        y="score",
        y_label=metric_label,
        color="split",
        references=refs,
        series_options={"Test": {"symbol": "diamond"}},
        hover=["train_rows", "scored_rows"],
    )


def training_history(history, **options):
    return _plot(
        base.line,
        history,
        options,
        title="Training history",
        x="step",
        x_label="Step",
        y="value",
        y_label="Value",
        color="split",
        facet_col="fold" if "fold" in history else None,
        facet_row="metric",
        shared_yaxis=False,
    )


def feature_importance(features, **options):
    return _plot(
        base.bar,
        features,
        options,
        title="Feature importance",
        x="feature",
        x_label="Feature",
        y="value",
        y_label="Importance",
        order_by="rank",
        orientation="horizontal",
        facet_col="fold" if "fold" in features else None,
        hover=["rank", "method", "scale", "source_feature"],
    )


def feature_drift(features, **options):
    return _plot(
        base.bar,
        features,
        options,
        title="Feature drift",
        x="feature",
        x_label="Feature",
        y="distance",
        y_label="Distance",
        orientation="horizontal",
        facet_col="method",
        hover=["train_missing", "test_missing", "reason"],
    )


def segments(groups, *, metric_label="Score", **options):
    overall = groups.loc[groups.is_reference, "value"].dropna()
    refs = [
        {"value": value, "label": f"Overall {value:.4g}"} for value in overall.unique()
    ]
    rows = groups.loc[~groups.is_reference].copy()
    rows["label"] = rows.label.fillna("(missing)")
    return _plot(
        base.bar,
        rows,
        options,
        title="Segment scores",
        x="label",
        x_label="Segment",
        category_x=True,
        y="value",
        y_label=metric_label,
        facet_col="dimension",
        references=refs,
        hover=[
            "rows",
            "share",
            "reason",
            "status",
            "valid_folds",
            "planned_folds",
            "std",
            "split",
        ],
    )

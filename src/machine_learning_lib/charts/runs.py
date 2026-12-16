"""Translate saved measurements into ordinary tabular inputs for the presets."""

import pandas as pd

from . import base, presets
from .catalog import CANDIDATES


def _choose_metric(source, name, info, metric):
    choices = info.get("metrics", [])
    if metric is not None and metric not in choices:
        raise ValueError(
            f"Unknown metric {metric!r} for {name}. Available metrics: {choices}"
        )
    if metric or not choices or name == "training_history":
        return metric
    if source.objective in choices:
        return source.objective
    if len(choices) == 1:
        return choices[0]
    raise ValueError(f"Choose a metric from {choices}")


def _at_point(data, point):
    if "point_id" not in data:
        return data
    points = data.point_id.dropna().unique().tolist()
    if point is None and len(points) == 1:
        point = points[0]
    if point not in points:
        raise ValueError(f"Choose a saved point from {points}")
    return data.loc[data.point_id.eq(point)].copy()


def _candidates(source, name, metric, data, folds):
    run = source.run
    x = CANDIDATES[name][2]
    selected = data.loc[data.selected.eq(True)]
    if (
        len(selected) != 1
        or selected.point_id.iloc[0] != run.selected_point
        or data.point_id.duplicated().any()
    ):
        raise ValueError("Saved selected point and candidate rows disagree")
    value = selected[x].iloc[0]
    policy = source.plan.get("options", {}).get("parameters", {})
    if (
        name in ("learning_curve", "time_learning_curve")
        and policy.get("report_at", value) != value
    ):
        raise ValueError("Saved selected point disagrees with report_at")
    data = data.copy()
    sizes = (
        folds.sort_values("fold")
        .groupby("point_id")
        .train_rows.agg(lambda sizes: ", ".join(map(str, sizes)))
    )
    data["train_rows"] = data.point_id.map(sizes)
    data["split"] = "Validation"
    data["reported"] = data.selected
    data["score"] = data[f"validation/{metric}"]
    if data.score.isna().all():
        raise ValueError(f"No measured validation scores for {metric}")
    data["sd"] = data.get(f"std/{metric}", float("nan"))
    if data.sd.isna().any():
        source.warnings.append(
            "Some validation points have no recorded standard deviation"
        )
    if data.score.isna().any() or data.train_rows.isna().any():
        source.warnings.append(
            "Missing validation scores or training sizes are shown as gaps"
        )
    if "features" in data:
        data["features"] = data.features.map(lambda values: ", ".join(values))
    if name == "tuning_history":
        data = data.sort_values("trial")
        params = [c for c in data if ".parameters." in c or c.startswith("parameters.")]
        data["parameters"] = (
            [
                ", ".join(f"{k}={v}" for k, v in row.items())
                for row in data[params].to_dict("records")
            ]
            if params
            else ""
        )
    parts = [data]
    test = run.metrics.get(f"test/{metric}")
    if pd.notna(test):
        parts.append(
            data.loc[data.selected].assign(
                split="Test", score=test, sd=float("nan"), reported=False
            )
        )
    else:
        source.warnings.append(f"No test score recorded for {metric}")
    if name == "tuning_history" and metric == source.objective:
        direction = source.direction(metric)
        if direction in ("min", "max"):
            best = data.score.cummin() if direction == "min" else data.score.cummax()
            parts.append(
                data.assign(
                    split="Best so far",
                    score=best,
                    sd=float("nan"),
                    reported=False,
                    parameters="",
                    train_rows="",
                )
            )
    if name in ("learning_curve", "time_learning_curve"):
        at = f"{value:.0%}" if x == "fraction" else f"{value} days"
        selection = f"reporting point at {at}"
    else:
        setting = presets.parameter_label(value)
        selection = f"selected {x.replace('_', ' ')} ({setting}) for {source.objective}"
    if pd.isna(selected[f"validation/{metric}"].iloc[0]):
        note = f"The {selection} has no validation score for {metric}."
    else:
        note = f"The ring marks the {selection}."
    if data.sd.notna().any():
        note += " Whiskers show ±1 fold SD."
    return pd.concat(parts, ignore_index=True), note


def _fold_scores(source, folds, point, metric):
    chosen = _at_point(folds, point).sort_values("fold")
    parts = []
    for split in ("validation", "test"):
        if split == "test" and point != source.run.selected_point:
            continue
        col = f"{split}/{metric}"
        if col not in chosen or chosen[col].isna().all():
            source.warnings.append(f"No {split} scores recorded for {metric}")
            continue
        if chosen[col].isna().any():
            source.warnings.append(f"Some {split} folds have no measured {metric}")
        parts.append(
            chosen.assign(
                split=split.capitalize(),
                score=chosen[col],
                scored_rows=chosen.get(f"{split}_rows"),
            )
        )
    if not parts:
        raise ValueError(f"No measured folds at point {point} for {metric}")
    note = f"Point {point}."
    if len(parts) == 2:
        note += " Each test dot scores a different model on the same test rows."
    return pd.concat(parts, ignore_index=True), note


def _subtitle(source, metric):
    definition = source.plan.get("metric_definitions", {}).get(metric, {})
    unit = definition.get("unit")
    label = metric + (f" ({unit})" if unit else "")
    direction = {"min": "lower is better", "max": "higher is better"}.get(
        source.direction(metric)
    )
    return label, f"{label} · {direction}" if direction else label


def _annotate(source, options, note, count):
    caption = options.get("caption", note)
    origin = f"{source.run.template} · {source.run.run_id}"
    if count:
        origin += f" · {count} fold{'s' if count != 1 else ''}"
    options["caption"] = "\n".join(filter(None, (caption, origin)))


def _preset(source, name, info, metric, point, dimension, options):
    run = source.run
    tables = info["tables"]
    data = source.table(tables[0])
    note = ""
    count = (
        run.headline.fits
        if run.headline and run.headline.aggregation == "mean"
        else None
    )
    if metric and name != "training_history":
        label, subtitle = _subtitle(source, metric)
        options.setdefault("metric_label", label)
        options.setdefault("subtitle", subtitle)
    if name in CANDIDATES:
        folds = source.table("folds")
        count = folds.fold.nunique()
        data, note = _candidates(source, name, metric, data, folds)
    elif name == "cross_validation":
        data, note = _fold_scores(source, data, point, metric)
        count = data.fold.nunique()
    elif name in ("training_history", "feature_importance"):
        data = _at_point(data, point)
        if "fold" in data:
            count = data.fold.nunique()
        if name == "training_history":
            if metric:
                data = data.loc[data.metric.eq(metric)]
            if "stopping" in data.split.values:
                note = "Stopping scores come from the inner early-stopping sample."
        else:
            detail = (
                [
                    " · ".join(map(str, item))
                    for item in data[["method", "scale"]].drop_duplicates().values
                ]
                if {"method", "scale"} <= set(data)
                else []
            )
            options.setdefault("subtitle", ", ".join(detail))
            note = "Features are ordered by saved rank within each fit."
    elif name == "feature_drift":
        diagnostics = source.table("diagnostics")
        count = len(diagnostics)
        auc = run.metrics.get("validation/roc_auc")
        if auc is not None:
            options.setdefault(
                "subtitle", f"Origin classifier · validation ROC AUC {auc:.4f}"
            )
        note = "Distances compare observed values. Hover for missing rates."
    elif name == "segments":
        data = data.loc[data.metric.eq(metric)]
        if dimension:
            if dimension not in info["dimensions"]:
                raise ValueError(f"Choose a dimension from {info['dimensions']}")
            data = data.loc[data.dimension.eq(dimension) | data.is_reference]
        if data.loc[~data.is_reference, "value"].dropna().empty:
            raise ValueError(f"No measured groups for {metric} in this dimension")
        note = (
            "The dotted line shows the overall score."
            if data.is_reference.any()
            else ""
        )
    if "reason" in data:
        source.warnings.extend(
            str(reason) for reason in data.reason.dropna().unique() if reason
        )
    _annotate(source, options, note, count)
    return getattr(presets, name)(data, **options)


def render(
    source,
    name,
    *,
    metric=None,
    point=None,
    dimension=None,
    table=None,
    kind=None,
    **options,
):
    run = source.run
    name = name or source.default()
    if not name:
        raise ValueError("no_chart_data: use --list to inspect available outputs")
    if name == "table":
        if not table or not kind or not options.get("x"):
            raise ValueError("Table charts require table, kind and x")
        if point or dimension:
            raise ValueError("Point and dimension filters require a named chart")
        tables = [table]
        _annotate(source, options, "", None)
        result = base.create_chart(source.table(table), kind, metric=metric, **options)
    else:
        if table or kind:
            raise ValueError("Use the table chart for table and kind mappings")
        info = source.describe(name)
        for key, value in (("dimension", dimension), ("point", point)):
            if value is not None and key not in info["options"]:
                raise ValueError(f"{name} does not accept {key}")
        metric = _choose_metric(source, name, info, metric)
        tables = info["tables"]
        if "point" in info["options"]:
            point = point or run.selected_point
        result = _preset(source, name, info, metric, point, dimension, options)
    result.metadata.update(
        run_id=run.run_id,
        task=run.task,
        chart=name,
        metric=metric,
        direction=source.direction(metric) if name != "training_history" else None,
        selected_point=run.selected_point,
        tables=tables,
    )
    if point:
        result.metadata["point"] = point
    result.warnings.extend(source.warnings)
    return result

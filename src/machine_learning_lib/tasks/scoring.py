"""Evaluate a single fit and collect its requested diagnostics."""

from dataclasses import asdict

import pandas as pd

from ..contracts import TaskContext
from ..types import TaskResult


def predict_batch(predictor, batch, features=None):
    """Subset predictor inputs while preserving the complete batch for evaluation."""
    inputs = batch.X
    if features is not None and tuple(inputs) != features:
        inputs = inputs.loc[:, list(features)]
    return predictor.predict(inputs, context=batch.inference_context)


def score_fit(
    ctx: TaskContext, predictor, batch, *, point_id: str, fold: int = 0, fit=None, features=None
) -> TaskResult:
    split = ctx.options.score_on
    predictions = predict_batch(predictor, batch, features)
    report = ctx.evaluate(batch, predictions)
    metrics = {f"{split}/{key}": score for key, score in report.scalars.items()}
    tables = dict(report.tables)
    for name in ("segments", "operating_points"):
        if name in tables:
            tables[name] = tables[name].assign(split=split, point_id=point_id, fold=fold)
    diagnostics = {"counts": dict(report.counts), "undefined": dict(report.undefined)}
    if fit is not None:
        diagnostics["model_card"] = {
            "inputs": asdict(predictor.input_schema),
            "outputs": asdict(predictor.output_schema),
        }
        for name, stage in [
            ("calibration", predictor.calibrator),
            *((f"postprocessors/{i}", item) for i, item in enumerate(predictor.postprocessors)),
        ]:
            if hasattr(stage, "fallback_counts"):
                diagnostics[name] = {"fallback_counts": dict(stage.fallback_counts)}
    for name, item in ctx.collect_diagnostics(fit or {}, predictions).items():
        if isinstance(item, pd.DataFrame):
            if name in tables:
                raise ValueError(f"Conflicting output table {name}")
            if name in ("training_history", "feature_importance"):
                item = item.assign(point_id=point_id, fold=fold)
            tables[name] = item
            diagnostics[name] = {"status": "available", "rows": len(item)}
        else:
            diagnostics[name] = item
    return TaskResult(metrics, tables, diagnostics)

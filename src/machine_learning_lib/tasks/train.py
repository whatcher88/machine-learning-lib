"""Single-fit training and evaluation of a frozen predictor."""

from dataclasses import asdict

import pandas as pd

from ..contracts import Task, TaskContext
from ..types import TaskResult


def _score(ctx: TaskContext, predictor, *, fit=None) -> TaskResult:
    split = ctx.options.score_on
    batch = ctx.scoring_data(split)
    predictions = predictor.predict(batch.X, context=batch.inference_context)
    report = ctx.evaluate(batch, predictions)
    metrics = {f"{split}/{key}": score for key, score in report.scalars.items()}
    tables = dict(report.tables)
    for name in ("segments", "operating_points"):
        if name in tables:
            tables[name] = tables[name].assign(split=split, point_id="train", fold=0)
    if "segments" in tables and "unit" in tables["segments"] and predictor.output_schema.units:
        unit = predictor.output_schema.units
        tables["segments"]["unit"] = tables["segments"]["unit"].replace(
            {"target": unit, "target_squared": f"{unit}²"}
        )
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
            tables[name] = item
            diagnostics[name] = {"status": "available", "rows": len(item)}
        else:
            diagnostics[name] = item
    return TaskResult(metrics, tables, diagnostics, model=predictor if fit is not None else None)


class TrainTask(Task):
    def run(self, ctx: TaskContext) -> TaskResult:
        data = ctx.training_data()
        model = ctx.new_pipeline()
        fit = ctx.trainer.fit(
            model,
            data.train,
            stopping=data.stopping,
            calibration=data.calibration,
            correction=data.correction,
        )
        return _score(ctx, model, fit=fit)


class EvaluateTask(Task):
    def __init__(self, predictor):
        self.predictor = predictor

    def run(self, ctx: TaskContext) -> TaskResult:
        return _score(ctx, self.predictor)

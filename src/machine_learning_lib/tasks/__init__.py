"""Project-bound task services. Only the backend may publish a result."""

from math import isfinite

import pandas as pd

from ..evaluation import evaluate
from ..training import Trainer
from ..types import TaskResult
from .train import EvaluateTask, TrainTask


class LocalTaskContext:
    def __init__(self, project, request, dataset, *, predictor=None, frozen_scoring=None):
        self.project = project
        self.request = request
        self.options = request.options
        self._dataset = dataset
        self._pipeline = None
        self.predictor = predictor
        self._frozen_scoring = frozen_scoring or {}
        diagnostics = frozenset(
            key
            for key in ("training_history", "feature_importance")
            if self.options.outputs.get(key)
        )
        self.trainer = Trainer(request.trainer, registry=project.registry, diagnostics=diagnostics)

    def training_data(self):
        if self.predictor is not None:
            raise RuntimeError("Frozen evaluation cannot access training data")
        return self._dataset.training_data()

    def new_pipeline(self):
        if self.predictor is not None:
            raise RuntimeError("Frozen evaluation cannot fit another model")
        self._pipeline = self.project.build_pipeline(self.request)
        return self._pipeline

    def scoring_data(self, split):
        if split != self.options.score_on:
            raise ValueError(f"Only {self.options.score_on} scoring was requested")
        if (
            split == "test"
            and self.predictor is None
            and (self._pipeline is None or self._pipeline.output_schema is None)
        ):
            raise RuntimeError("Cannot request test rows before fitting the selected model")
        return self._dataset.scoring_data(split)

    def evaluate(self, batch, predictions):
        schema = (self.predictor or self._pipeline).output_schema
        if schema.classes and not batch.y.isin(schema.classes).all():
            raise ValueError("Scored labels must be present in the fitted model's classes")
        report = evaluate(
            batch,
            predictions,
            self.request.evaluation,
            registry=self.project.registry,
            positive_class=schema.positive_class,
            segments=self.request.segments if self.options.outputs.get("segments") else None,
            **self._frozen_scoring,
        )
        objective = self.request.trainer.optimize
        if objective not in report.scalars:
            raise ValueError(f"Undefined objective {objective}: {report.undefined.get(objective)}")
        return report

    def collect_diagnostics(self, fit, predictions):
        collected = {"sampling": fit["sampling"]} if "sampling" in fit else {}
        for name in ("training_history", "feature_importance"):
            config = self.options.outputs.get(name)
            if not config:
                continue
            value = fit.get(name)
            if not isinstance(value, pd.DataFrame):
                collected[name] = value or {"status": "unavailable", "reason": "No data returned"}
                continue
            frame = value.copy()
            required = (
                {"step", "split", "metric", "value"}
                if name == "training_history"
                else {"feature", "source_feature", "method", "scale", "value"}
            )
            if missing := required - set(frame):
                collected[name] = {
                    "status": "warning",
                    "reason": f"Missing fields {sorted(missing)}",
                }
                continue
            if name == "feature_importance":
                frame = frame.sort_values("value", key=abs, ascending=False, kind="stable")
                frame["rank"] = range(1, len(frame) + 1)
                if isinstance(config, dict) and config.get("top_k"):
                    frame = frame.head(config["top_k"])
            collected[name] = frame.assign(point_id="train", fold=0).reset_index(drop=True)
        if self.options.outputs.get("predictions"):
            frame = predictions.fields.copy()
            if predictions.probabilities is not None:
                matrix = predictions.probabilities.add_prefix("probability.")
                frame = frame.join(matrix)
            collected["predictions"] = frame
        return collected


def run_task(ctx: LocalTaskContext) -> TaskResult:
    name = ctx.request.task
    if name == "train":
        task = TrainTask()
    elif name == "evaluate":
        if ctx.predictor is None:
            raise ValueError("Evaluation requires a frozen model")
        task = EvaluateTask(ctx.predictor)
    else:
        task = ctx.project.registry.lookup("task", name).create(**ctx.options.parameters)
    result = task.run(ctx)
    if not isinstance(result, TaskResult) or result.schema_version != 1:
        raise ValueError("Expected a version 1 TaskResult")
    if any(not isfinite(value) for value in result.metrics.values()):
        raise ValueError("Expected finite task metrics")
    if (result.model is not None) != (name == "train"):
        raise ValueError("Only train publishes a model")
    for key, frame in result.tables.items():
        if not key or not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
            raise ValueError(f"Invalid output table {key!r}")
    return result


__all__ = ["EvaluateTask", "LocalTaskContext", "TrainTask", "run_task"]

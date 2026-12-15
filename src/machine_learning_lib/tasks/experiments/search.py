"""Run cross-validation for each candidate and test only the selected candidate."""

from collections import defaultdict
from dataclasses import replace

import pandas as pd

from ...evaluation import metric_definitions
from ...types import TaskResult
from ..context import LocalTaskContext
from ..cross_validation import (
    CrossValidationResult,
    evaluate_folds_on_test,
    fit_cross_validation,
)
from .options import checked_parameters


def parameter_point(ctx: LocalTaskContext, updates: dict) -> LocalTaskContext:
    request = ctx.request
    pipeline = request.pipeline
    estimator = pipeline.estimator
    entry = ctx.project.registry.lookup("estimator", estimator.name, problem=request.problem)
    params = checked_parameters(entry, request.problem, estimator.parameters, updates)
    pipeline = replace(pipeline, estimator=replace(estimator, parameters=params))
    return ctx.for_point(replace(request, pipeline=pipeline))


class ExperimentRunner:
    """Select by validation scores unless a learning curve specifies a report point."""

    def __init__(self, ctx: LocalTaskContext, *, report_point: str | None = None):
        self.report_point = report_point
        self.ctx = ctx
        policy = ctx.request.trainer
        definitions = metric_definitions(ctx.request.evaluation, ctx.project.registry)
        self.order = [(policy.optimize, policy.direction)]
        for name in policy.tie_break:
            if name not in definitions:
                raise ValueError(f"Unknown tie-break metric {name}")
            self.order.append((name, definitions[name]["direction"]))
        self.best: CrossValidationResult | None = None
        self.points = []
        self.folds = []
        self.diagnostics = []
        self.outputs = defaultdict(list)

    def _key(self, point):
        return tuple(
            point.validation[name] if direction == "min" else -point.validation[name]
            for name, direction in self.order
        )

    def run_candidate(
        self, ctx: LocalTaskContext, point_id: str, *, prepare_fold=None, **details
    ) -> CrossValidationResult:
        """Record every fold's validation scores and keep the selected models for testing."""
        point = fit_cross_validation(ctx, point_id, prepare_fold=prepare_fold)
        self.points.append(
            {
                "point_id": point_id,
                **details,
                **{f"validation/{name}": value for name, value in point.validation.items()},
                **{f"std/{name}": stat["std"] for name, stat in point.stats.items()},
            }
        )
        self.folds.extend(fold.validation_row(point_id) for fold in point.folds)
        # Strict comparison preserves the first point on an exact tie.
        if self.report_point is not None:
            choose = point_id == self.report_point
        else:
            choose = self.best is None or self._key(point) < self._key(self.best)
        if choose:
            if self.best is not None:
                self._discard(self.best)
            self.best = point
        else:
            self._discard(point)
        return point

    def _discard(self, point: CrossValidationResult) -> None:
        for fold in point.folds:
            identity = {"point_id": point.point_id, "fold": fold.number}
            status = {}
            for name, item in fold.context.collect_fit_diagnostics(
                fold.diagnostics, unselected=True
            ).items():
                if isinstance(item, pd.DataFrame):
                    self.outputs[name].append(item.assign(**identity))
                    status[name] = {"status": "available", "rows": len(item)}
                else:
                    status[name] = item
            if status or fold.undefined:
                self.diagnostics.append(
                    {**identity, "validation_undefined": fold.undefined, **status}
                )

    def evaluate_selected_candidate(self, table: str) -> TaskResult:
        """Add the selected candidate's test scores to the experiment's validation results."""
        if self.best is None:
            raise ValueError("Expected at least one complete validation point")
        result = evaluate_folds_on_test(self.ctx, self.best)
        tables = dict(result.tables)
        points = pd.DataFrame(self.points)
        tables[table] = points.assign(selected=points.point_id == result.selected_point)
        folds = pd.DataFrame(self.folds)
        tested = tables["folds"]
        columns = [
            "point_id",
            "fold",
            "test_rows",
            *(key for key in tested if key.startswith("test/")),
        ]
        folds = folds.merge(tested[columns], on=["point_id", "fold"], how="left", validate="1:1")
        tables["folds"] = folds.assign(selected=folds.point_id == result.selected_point)
        for name, frames in self.outputs.items():
            if name in tables:
                frames.append(tables[name])
            tables[name] = pd.concat(frames, ignore_index=True)
        diagnostics = {**result.diagnostics, "unselected_folds": self.diagnostics}
        return replace(result, tables=tables, diagnostics=diagnostics)

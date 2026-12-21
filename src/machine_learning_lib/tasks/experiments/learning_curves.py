"""Vary only the training batch and freeze the report point before the first fit."""

from dataclasses import fields, replace
from functools import partial
from math import ceil
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import Field, PositiveInt

from ... import register
from ...contracts import Task
from ...types import Batch, DatasetSpec, ResolvedRequest, TaskResult, TrainingData
from ..context import LocalTaskContext
from .options import ExperimentOptions
from .search import ExperimentRunner

Fraction = Annotated[float, Field(gt=0, le=1)]


def _check_sizes(sizes, report_at):
    if report_at not in sizes or len(sizes) != len(set(sizes)):
        raise ValueError("Expected distinct sizes including report_at")


class LearningCurveOptions(ExperimentOptions):
    fractions: list[Fraction] = Field(min_length=1)
    report_at: Fraction

    def check_recipe(self, template, registry):
        _check_sizes(self.fractions, self.report_at)


class TimeLearningCurveOptions(ExperimentOptions):
    window_days: list[PositiveInt] = Field(min_length=1)
    report_at: PositiveInt

    def check_recipe(self, template, registry):
        _check_sizes(self.window_days, self.report_at)
        if (
            not template.dataset.split
            or not template.dataset.split.time_col
            or template.tasks[self.cv]["splitter"] != "forward_time"
        ):
            raise ValueError("Time windows require forward_time folds and a time_col")


def experiment_dataset(request: ResolvedRequest) -> DatasetSpec:
    """Keep training dates available for windowing without adding a predictor input."""
    spec = request.dataset
    if request.task == "time_learning_curves":
        day = spec.time_col
        if day not in (*spec.key, *spec.features, *spec.context, *spec.inference_context):
            return replace(spec, context=(*spec.context, day))
    return spec


def _dates(train, column):
    if column in train.keys.names:
        return train.keys.get_level_values(column)
    for frame in (train.X, train.context, train.inference_context):
        if frame is not None and column in frame:
            return frame[column]
    raise ValueError(f"Missing training dates for {column}")


def _prepare(data: TrainingData, *, size, seed, time_col) -> TrainingData:
    train = data.train
    if time_col:
        days = pd.DatetimeIndex(_dates(train, time_col))
        if (days.max() - days.min()).days + 1 < size:
            raise ValueError(f"Insufficient training history for a {size}-day window")
        positions = np.flatnonzero(days >= days.max() - pd.Timedelta(days=size - 1))
    else:
        # Each fraction takes a prefix of the same seeded permutation, in source order.
        n = len(train.keys)
        positions = np.sort(np.random.default_rng(seed).permutation(n)[: ceil(n * size)])
    selected = {
        field.name: values.iloc[positions]
        for field in fields(Batch)
        if (values := getattr(train, field.name)) is not None
    }
    return replace(data, train=Batch(**selected))


def _curve(ctx, sizes, attribute, *, time_col=None):
    report = sizes.index(ctx.options.parameters["report_at"])
    runner = ExperimentRunner(ctx, report_point=f"point_{report}")
    for i, size in enumerate(sizes):
        prepare = partial(_prepare, size=size, seed=ctx.request.trainer.seed, time_col=time_col)
        runner.run_candidate(ctx, f"point_{i}", prepare_fold=prepare, **{attribute: size})
    return runner.evaluate_selected_candidate("curve")


@register.task("learning_curves")
class LearningCurvesTask(Task):
    options_schema = LearningCurveOptions

    def run(self, ctx: LocalTaskContext) -> TaskResult:
        return _curve(ctx, ctx.options.parameters["fractions"], "fraction")


@register.task("time_learning_curves")
class TimeLearningCurvesTask(Task):
    options_schema = TimeLearningCurveOptions

    def run(self, ctx: LocalTaskContext) -> TaskResult:
        return _curve(
            ctx,
            ctx.options.parameters["window_days"],
            "window_days",
            time_col=ctx.request.dataset.time_col,
        )

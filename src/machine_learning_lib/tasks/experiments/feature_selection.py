"""Backward elimination using the same fitted folds as the validation report."""

from dataclasses import replace
from functools import partial
from statistics import mean

import numpy as np
import pandas as pd
from pydantic import PositiveInt

from ... import register
from ...contracts import Task
from ...types import TaskResult, TrainingData
from ..context import LocalTaskContext
from ..cross_validation import CrossValidationResult
from ..scoring import predict_batch
from .options import ExperimentOptions
from .search import ExperimentRunner


class FeatureSelectionOptions(ExperimentOptions):
    min_features: PositiveInt
    step: PositiveInt = 1

    def check_recipe(self, template, registry):
        if self.min_features > len(template.dataset.features):
            raise ValueError("min_features exceeds the available feature count")


def _subset(request, features):
    groups = []
    for group in request.pipeline.preprocessors:
        columns = tuple(name for name in group.columns if name in features)
        if columns:
            groups.append(replace(group, columns=columns))
    return replace(
        request,
        dataset=replace(request.dataset, features=features),
        pipeline=replace(request.pipeline, preprocessors=tuple(groups)),
    )


def _training_subset(data: TrainingData, features: tuple[str, ...]) -> TrainingData:
    def project(batch):
        if batch is None:
            return None
        return replace(batch, X=batch.X.loc[:, list(features)])

    # Training filters may still refer to omitted columns after preprocessing.
    train = project(data.train)
    extra = data.train.X.drop(columns=list(features))
    if not extra.empty:
        context = train.context
        if context is not None:
            extra = context.join(extra.drop(columns=context.columns, errors="ignore"))
        train = replace(train, context=extra)
    return replace(
        data,
        train=train,
        stopping=project(data.stopping),
        calibration=project(data.calibration),
        correction=project(data.correction),
    )


def _native(point: CrossValidationResult, features):
    """Sum expanded columns within a fold, then weight each fold equally."""
    scores = {name: [] for name in features}
    methods = set()
    for fold in point.folds:
        frame = fold.diagnostics.get("feature_importance")
        schema = fold.predictor.input_schema
        if (
            not isinstance(frame, pd.DataFrame)
            or not {"feature", "source_feature", "method", "scale", "value"} <= set(frame)
            or frame[["method", "scale", "value"]].isna().any().any()
            or not frame.feature.is_unique
            or dict(zip(frame.feature, frame.source_feature)) != dict(schema.source_columns)
            or set(frame.source_feature) != set(features)
            or not np.isfinite(frame.value).all()
        ):
            raise ValueError(f"Expected complete native feature importance in fold {fold.number}")
        methods.update(zip(frame.method, frame.scale))
        for name, values in frame.groupby("source_feature"):
            scores[name].append(float(values.value.abs().sum()))
    if len(methods) != 1:
        raise ValueError("Inconsistent feature importance methods or scales")
    return {name: mean(values) for name, values in scores.items()}


def _permutation(ctx, point, features):
    """For estimators without native importance, measure validation loss of signal."""
    policy = ctx.request.trainer
    scores = {name: [] for name in features}
    for fold, (_, data) in zip(point.folds, ctx.fold_contexts(), strict=True):
        batch = data.validation
        rng = np.random.default_rng([policy.seed, fold.number])
        order = rng.permutation(len(batch.keys))
        for name in features:
            shuffled = batch.X[name].array.take(order)
            inputs = replace(batch, X=batch.X.assign(**{name: shuffled}))
            predictions = predict_batch(fold.predictor, inputs, features)
            report = fold.context.evaluate(batch, predictions, include_segments=False)
            change = report.scalars[policy.optimize] - fold.validation[policy.optimize]
            scores[name].append(change if policy.direction == "min" else -change)
    return {name: mean(values) for name, values in scores.items()}


@register.task("feature_selection")
class FeatureSelectionTask(Task):
    options_schema = FeatureSelectionOptions

    def run(self, ctx: LocalTaskContext) -> TaskResult:
        params = ctx.options.parameters
        minimum = params["min_features"]
        features = ctx.request.dataset.features
        if not 1 <= minimum <= len(features) or params["step"] < 1:
            raise ValueError("Expected a valid feature count and positive elimination step")
        estimator = ctx.project.registry.lookup(
            "estimator", ctx.request.pipeline.estimator.name, problem=ctx.request.problem
        )
        native = estimator.capabilities.feature_importance
        runner = ExperimentRunner(ctx)
        while len(features) >= minimum:
            required = (
                frozenset({"feature_importance"})
                if native and len(features) > minimum
                else frozenset()
            )
            candidate = ctx.for_point(_subset(ctx.request, features), required_diagnostics=required)
            point = runner.run_candidate(
                candidate,
                f"features_{len(features)}",
                prepare_fold=partial(_training_subset, features=features),
                n_features=len(features),
                features=list(features),
            )
            if len(features) == minimum:
                break
            scores = _native(point, features) if native else _permutation(ctx, point, features)
            count = min(params["step"], len(features) - minimum)
            # Stable ordering resolves equal importances in the recipe's column order.
            dropped = set(sorted(features, key=scores.get)[:count])
            features = tuple(name for name in features if name not in dropped)
            del point
        return runner.evaluate_selected_candidate("selection")

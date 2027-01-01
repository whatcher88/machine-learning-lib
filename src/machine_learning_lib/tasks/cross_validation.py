"""Fit one candidate across folds and evaluate its models on test only after selection."""

import warnings
from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from ..contracts import Task
from ..types import Diagnostics, Pipeline, TaskResult
from .aggregation import headline, summarize, summarize_segments
from .context import LocalTaskContext
from .scoring import predict_batch, score_fit


@dataclass(frozen=True)
class FittedFold:
    number: int
    context: LocalTaskContext
    predictor: Pipeline
    diagnostics: Diagnostics
    train_rows: int
    validation_rows: int
    validation: dict[str, float]
    undefined: dict[str, str]

    def validation_row(self, point_id: str) -> dict:
        return {
            "point_id": point_id,
            "fold": self.number,
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
            **{f"validation/{k}": v for k, v in self.validation.items()},
        }


@dataclass(frozen=True)
class CrossValidationResult:
    """One candidate's fitted fold models, mean validation scores and fold statistics."""

    point_id: str
    folds: tuple[FittedFold, ...]
    validation: dict[str, float]
    stats: dict


def fit_cross_validation(
    ctx: LocalTaskContext, point_id: str, *, prepare_fold=None
) -> CrossValidationResult:
    """Fit a fresh pipeline per fold and score it on that fold's validation rows."""
    folds = []
    for number, (local, data) in enumerate(ctx.fold_contexts()):
        if prepare_fold is not None:
            data = prepare_fold(data)
        validation = data.validation
        if validation is None:
            raise ValueError(f"Missing validation batch for fold {number}")
        predictor, fit = local.fit(data)
        predictions = predict_batch(predictor, validation, local.request.dataset.features)
        report = local.evaluate(validation, predictions, include_segments=False)
        folds.append(
            FittedFold(
                number,
                local,
                predictor,
                fit,
                len(data.train.keys),
                len(validation.keys),
                dict(report.scalars),
                dict(report.undefined),
            )
        )
    means, stats = summarize(
        {f.number: f.validation for f in folds},
        planned=ctx.options.parameters["folds"],
        policy=ctx.request.trainer,
    )
    return CrossValidationResult(point_id, tuple(folds), means, stats)


def evaluate_folds_on_test(ctx: LocalTaskContext, selected: CrossValidationResult) -> TaskResult:
    """Reuse the selected fold models on the shared test rows and average their scores."""
    planned = ctx.options.parameters["folds"]
    if [f.number for f in selected.folds] != list(range(planned)):
        raise ValueError(f"Expected all {planned} folds before test scoring")
    point = selected.point_id
    per_fold = []
    outputs = defaultdict(list)
    diagnostics = []
    scores = {}
    for number, fold in enumerate(selected.folds):
        batch = fold.context.scoring_data("test")
        report = score_fit(
            fold.context,
            fold.predictor,
            batch,
            point_id=point,
            fold=number,
            fit=fold.diagnostics,
            features=fold.context.request.dataset.features,
        )
        scores[number] = {k.removeprefix("test/"): v for k, v in report.metrics.items()}
        per_fold.append(
            {
                **fold.validation_row(point),
                "test_rows": len(batch.keys),
                **report.metrics,
            }
        )
        diagnostics.append(
            {
                "fold": number,
                "validation_undefined": fold.undefined,
                **report.diagnostics,
            }
        )
        for name, frame in report.tables.items():
            if name == "predictions":
                outputs[name].append(frame.assign(point_id=point))
            else:
                outputs[name].append(frame)
    policy = ctx.request.trainer
    test, stats = summarize(scores, planned=planned, policy=policy)
    metrics = {
        **{f"validation/{k}": v for k, v in selected.validation.items()},
        **{f"test/{k}": v for k, v in test.items()},
    }
    board = ctx.request.board
    if board is not None and board.segments:
        # A fold only warns when its segments fail. The mean of the others would pass for whole.
        absent = planned - len(outputs.get("segments", ()))
        if absent:
            outputs.pop("segments", None)
            warnings.warn(
                f"The segments of {board.name} were not kept: "
                f"{absent} of {planned} folds had none",
                stacklevel=2,
            )
    tables = {"folds": pd.DataFrame(per_fold)}
    for name, frames in outputs.items():
        if name == "predictions":
            tables[name] = pd.concat(frames, keys=range(planned), names=["fold"])
        elif name == "segments":
            tables[name] = summarize_segments(frames)
            tables["fold_segments"] = pd.concat(frames, ignore_index=True)
        else:
            tables[name] = pd.concat(frames, ignore_index=True)
    return TaskResult(
        metrics,
        tables,
        diagnostics={"folds": diagnostics, "validation": selected.stats, "test": stats},
        selected_point=point,
        headline=headline(policy, point, metrics, planned, stats[policy.optimize]["std"]),
    )


class CrossValidationTask(Task):
    def run(self, ctx: LocalTaskContext) -> TaskResult:
        result = fit_cross_validation(ctx, "all_folds")
        return evaluate_folds_on_test(ctx, result)

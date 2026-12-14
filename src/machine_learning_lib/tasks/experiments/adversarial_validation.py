"""Predict population membership out of fold, independently of the business target."""

from collections import defaultdict
from statistics import mean, stdev
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field

from ... import register
from ...contracts import Task
from ...evaluation import PipelineEvaluator
from ...evaluation.metrics import roc_auc
from ...pipeline import ColumnGroup, Pipeline
from ...pipeline.estimators.sklearn import RandomForestClassifier
from ...pipeline.preprocessors import ConstantImputer, OneHotEncoder
from ...training import Trainer
from ...types import Batch, TaskResult
from ..context import LocalTaskContext
from .options import TaskSettings


class AdversarialOptions(TaskSettings):
    supports_segments = False
    score_on: Literal["test"] = "test"
    folds: Annotated[int, Field(ge=2)] = 2
    log_to_leaderboard: Literal[False] = False


def _drift(train, test):
    """Compare observed values and report missingness separately on the original scale."""
    for name in train:
        left, right = train[name], test[name]
        numeric = left.dtype.kind in "iuf"
        first, second = (part.value_counts() for part in (left, right))
        distance = None
        if first.sum() and second.sum():
            first, second = first.align(second, fill_value=0)
            if numeric:
                first = first.sort_index().cumsum() / first.sum()
                second = second.sort_index().cumsum() / second.sum()
                distance = (first - second).abs().max()
            else:
                difference = first / first.sum() - second / second.sum()
                distance = min(1.0, difference.abs().sum() / 2)
        yield {
            "feature": name,
            "method": "ks" if numeric else "total_variation",
            "distance": distance,
            "train_missing": left.isna().mean(),
            "test_missing": right.isna().mean(),
            "reason": "no observed values" if distance is None else None,
        }


def _classifier(frame):
    numeric = [name for name in frame if frame[name].dtype.kind in "iuf"]
    categories = [name for name in frame if name not in numeric]
    groups = []
    if numeric:
        groups.append(ColumnGroup(numeric, [ConstantImputer(0)]))
    if categories:
        groups.append(ColumnGroup(categories, [OneHotEncoder()]))
    return Pipeline(
        problem="binary",
        estimator=RandomForestClassifier(n_estimators=64),
        preprocessors=groups,
    )


@register.task("adversarial_validation")
class AdversarialValidationTask(Task):
    options_schema = AdversarialOptions

    def run(self, ctx: LocalTaskContext) -> TaskResult:
        from sklearn.model_selection import StratifiedKFold

        train, test = ctx.diagnostic_features()
        folds = ctx.options.parameters["folds"]
        if min(len(train), len(test)) < folds:
            raise ValueError("Each diagnostic fold requires rows from both populations")
        features = pd.concat([train, test], verify_integrity=True)
        origin = pd.Series(features.index.isin(test.index).astype(int), index=features.index)
        seed = ctx.request.trainer.seed
        splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
        pipeline = _classifier(features)
        requested = frozenset(
            name
            for name in ("feature_importance", "training_history")
            if ctx.options.outputs.get(name)
        )
        trainer = Trainer(seed=seed, diagnostics=requested)
        evaluator = PipelineEvaluator([roc_auc])
        rows, statuses = [], []
        outputs = defaultdict(list)
        for number, (fit, held) in enumerate(splitter.split(features, origin)):
            fitted = trainer.fit(pipeline, Batch(features.iloc[fit], origin.iloc[fit]))
            batch = Batch(features.iloc[held], origin.iloc[held])
            report = evaluator.evaluate(fitted.pipeline, batch)
            rows.append(
                {
                    "fold": number,
                    "train_rows": len(fit),
                    "validation_rows": len(held),
                    "validation/roc_auc": report.metrics["roc_auc"],
                }
            )
            status = {"fold": number}
            for name, item in ctx.collect_diagnostics(fitted, report.predictions).items():
                if isinstance(item, pd.DataFrame):
                    outputs[name].append(item.assign(fold=number, point_id="diagnostic"))
                    status[name] = {"status": "available", "rows": len(item)}
                else:
                    status[name] = item
            statuses.append(status)
        scores = [row["validation/roc_auc"] for row in rows]
        tables = {
            name: pd.concat(parts, ignore_index=name != "predictions")
            for name, parts in outputs.items()
        }
        tables["diagnostics"] = pd.DataFrame(rows)
        tables["drift"] = pd.DataFrame(_drift(train, test))
        return TaskResult(
            metrics={"validation/roc_auc": mean(scores)},
            tables=tables,
            diagnostics={
                "diagnostic": True,
                "std": stdev(scores),
                "folds": statuses,
                "train_rows": len(train),
                "test_rows": len(test),
            },
        )

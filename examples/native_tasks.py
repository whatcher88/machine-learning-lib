"""Run the example.search calculations with Python objects and explicit loops.

Run from the checkout root with the Optuna extra installed.
    PYTHONPATH=tests/fixtures/example/src python examples/native_tasks.py
"""

from math import ceil
from pathlib import Path
from statistics import mean

import numpy as np
import optuna
import pandas as pd
from example_ml.evaluators import UnitErrors
from example_ml.postprocessors import ExpectedUnits
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

import machine_learning_lib as ml
from machine_learning_lib.evaluation.metrics import roc_auc
from machine_learning_lib.pipeline.estimators.sklearn import (
    LogisticRegression,
    RandomForestClassifier,
)

FEATURES = ("visits", "price")
VALUES = [0.1, 1.0, 10.0]
trainer = ml.Trainer(seed=42)
evaluator = ml.PipelineEvaluator([UnitErrors()])


def batch(rows, features):
    return ml.Batch(
        X=rows[list(features)],
        y=rows.units.gt(0).astype(int),
        context=rows[["units"]],
    )


def train(rows, *, C=1.0, features=FEATURES):
    recipe = ml.Pipeline(
        problem="binary",
        estimator=LogisticRegression(C=C),
        postprocessors=[ExpectedUnits(units_per_sale=2.0)],
    )
    return trainer.fit(recipe, batch(rows, features)).pipeline


def evaluate(model, rows):
    data = batch(rows, model.input_schema.names)
    return evaluator.evaluate(model, data).metrics["units_mae"]


def cross_validate(folds, *, C=1.0, features=FEATURES):
    models, scores = [], []
    for training, validation in folds:
        model = train(training, C=C, features=features)
        models.append(model)
        scores.append(evaluate(model, validation))
    return mean(scores), models


def report(task, candidates, test, *, report_at=None):
    """Choose by validation or a preset size. Only the selected models score the test rows."""
    scores = {key: score for key, (score, _) in candidates.items()}
    selected = min(scores, key=scores.get) if report_at is None else report_at
    _, models = candidates[selected]
    test_mae = mean(evaluate(model, test) for model in models)
    print(task, "validation", scores, "selected", selected, "test MAE", test_mae)


def tune(folds):
    trials = {}

    def objective(trial):
        C = trial.suggest_categorical("C", VALUES)
        trials[C] = cross_validate(folds, C=C)
        validation_mae, _ = trials[C]
        return validation_mae

    sampler = optuna.samplers.GridSampler({"C": VALUES}, seed=42)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=len(VALUES))
    return trials


def feature_selection(folds):
    # With two features there is one elimination step. Measure the increase in
    # validation error when each column is shuffled, then drop the least useful.
    full = cross_validate(folds)
    _, models = full
    changes = {name: [] for name in FEATURES}
    for i, (model, (_, validation)) in enumerate(zip(models, folds, strict=True)):
        rng = np.random.default_rng([42, i])
        original = evaluate(model, validation)
        for name in FEATURES:
            shuffled = validation.copy()
            shuffled[name] = rng.permutation(validation[name])
            changes[name].append(evaluate(model, shuffled) - original)
    drop = min(FEATURES, key=lambda name: mean(changes[name]))
    kept = tuple(name for name in FEATURES if name != drop)
    return {FEATURES: full, kept: cross_validate(folds, features=kept)}


def adversarial_validation(reference, test):
    # Predict which population a row belongs to using features alone.
    X = pd.concat([reference, test])[list(FEATURES)]
    origin = pd.Series(X.index.isin(test.index).astype(int), index=X.index)
    classifier = ml.Pipeline(problem="binary", estimator=RandomForestClassifier(n_estimators=64))
    scorer = ml.PipelineEvaluator([roc_auc])
    scores = []
    for fit, held in StratifiedKFold(2, shuffle=True, random_state=42).split(X, origin):
        model = trainer.fit(classifier, ml.Batch(X.iloc[fit], origin.iloc[fit])).pipeline
        result = scorer.evaluate(model, ml.Batch(X.iloc[held], origin.iloc[held]))
        scores.append(result.metrics["roc_auc"])
    print("adversarial_validation", "origin ROC AUC", mean(scores))


def main():
    source = Path(__file__).resolve().parents[1] / "tests/fixtures/example/data/rows.parquet"
    rows = pd.read_parquet(source).sort_values("day").set_index("id")
    # This fixture has one row per day and a one-day label gap.
    training, validation, test = rows.iloc[:5], rows.iloc[6:9], rows.iloc[10:]
    model = train(training)
    print("train", model.predict(test[list(FEATURES)]).fields)
    print("evaluate", "test MAE", evaluate(model, test))

    pool = rows.iloc[:9]
    splits = TimeSeriesSplit(n_splits=2, gap=1).split(pool)
    folds = [(pool.iloc[fit], pool.iloc[held]) for fit, held in splits]
    report("cross_validation", {"all_folds": cross_validate(folds)}, test)

    curve = {C: cross_validate(folds, C=C) for C in VALUES}
    report("validation_curves", curve, test)
    report("tune", tune(folds), test)

    # Reuse each fold's shuffle so larger fractions include the smaller samples.
    fractions, report_at = [0.75, 1.0], 1.0
    orders = [np.random.default_rng(42).permutation(len(fit)) for fit, _ in folds]
    learning = {}
    for fraction in fractions:
        smaller = []
        for (fit, held), order in zip(folds, orders, strict=True):
            positions = np.sort(order[: ceil(len(fit) * fraction)])
            smaller.append((fit.iloc[positions], held))
        learning[fraction] = cross_validate(smaller)
    report("learning_curves", learning, test, report_at=report_at)

    # Each training row here represents one whole day.
    windows, report_at = [2], 2
    by_time = {}
    for days in windows:
        recent = [(fit.tail(days), held) for fit, held in folds]
        by_time[days] = cross_validate(recent)
    report("time_learning_curves", by_time, test, report_at=report_at)
    report("feature_selection", feature_selection(folds), test)
    adversarial_validation(pd.concat([training, validation]), test)


if __name__ == "__main__":
    main()

"""Reproduce the storefront baseline with calendar splits and direct Python objects."""

import os
import sys
from pathlib import Path

import pandas as pd

import machine_learning_lib as ml
from machine_learning_lib.evaluation.metrics import binary_log_loss, brier_score, roc_auc
from machine_learning_lib.pipeline.calibrators import Platt
from machine_learning_lib.pipeline.estimators.sklearn import LogisticRegression
from machine_learning_lib.pipeline.postprocessors import Threshold
from machine_learning_lib.pipeline.preprocessors import (
    ConstantImputer,
    Imputer,
    OneHotEncoder,
    RareCategories,
    StandardScaler,
)

# Import the same project code the managed worker packages.
root = Path(os.environ["ML_PROJECT"])
sys.path.insert(0, str(root / "src"))
from example_ml.evaluators import UnitErrors  # noqa: E402
from example_ml.postprocessors import ExpectedUnits  # noqa: E402

sessions = pd.read_parquet(root / "data/sessions.parquet").set_index("id")
dates = pd.to_datetime(sessions["day"])
fit_rows = sessions.loc[dates < "2026-01-12"]
calibration_rows = sessions.loc[dates.between("2026-01-12", "2026-01-13")]
validation_rows = sessions.loc[dates.between("2026-01-14", "2026-01-15")]
test_rows = sessions.loc[dates >= "2026-01-16"]

features = ["visits", "channel"]
train = ml.Batch(X=fit_rows[features], y=fit_rows["converted"])
calibration = ml.Batch(X=calibration_rows[features], y=calibration_rows["converted"])
test = ml.Batch(
    X=test_rows[features],
    y=test_rows["converted"],
    context=test_rows[["units"]],
)
print(len(train.keys), len(calibration.keys), len(validation_rows), len(test.keys))

recipe = ml.Pipeline(
    problem=ml.BinaryClassification(positive_class=1),
    preprocessors=[
        ml.ColumnGroup(["visits"], [Imputer(strategy="median"), StandardScaler()]),
        ml.ColumnGroup(
            ["channel"],
            [ConstantImputer(value="unknown"), RareCategories(min_count=6), OneHotEncoder()],
        ),
    ],
    estimator=LogisticRegression(C=1.0),
    calibrator=Platt(),
    postprocessors=[Threshold(cutoff=0.30), ExpectedUnits(units_per_sale=2.0)],
)
fit = ml.Trainer(seed=42).fit(recipe, train_data=train, calibration_data=calibration)
evaluator = ml.PipelineEvaluator(
    metrics=[UnitErrors(), binary_log_loss, brier_score, roc_auc],
    segments=["channel"],
)
report = evaluator.evaluate(fit.pipeline, test)
print(report.predictions.fields.loc[[3032]].round(5))
print({name: round(score, 5) for name, score in report.metrics.items()})

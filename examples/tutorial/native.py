"""Reproduce the Titanic baseline with direct Python objects instead of YAML."""

import os
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

import machine_learning_lib as ml
from machine_learning_lib.evaluation.metrics import binary_log_loss, brier_score, roc_auc
from machine_learning_lib.pipeline.estimators.sklearn import LogisticRegression
from machine_learning_lib.pipeline.postprocessors import Threshold
from machine_learning_lib.pipeline.preprocessors import (
    ConstantImputer,
    Imputer,
    OneHotEncoder,
    RareCategories,
    StandardScaler,
)

# Import the same project code the managed run packages.
root = Path(os.environ["ML_PROJECT"])
sys.path.insert(0, str(root / "src"))
from tutorial_ml.metrics import binary_accuracy  # noqa: E402
from tutorial_ml.preprocessors import FamilySize, TitleFromName  # noqa: E402
from tutorial_ml.sources import Titanic  # noqa: E402

passengers = Titanic().read(None).set_index("passenger_id").sort_index()
pool = passengers[passengers.split == "train"]
test_rows = passengers[passengers.split == "test"]
# dataset.split: hold out 20% of the pool for validation, keeping the survival rate.
fit_at, validation_at = train_test_split(
    range(len(pool)), test_size=0.2, random_state=42, stratify=pool["survived"]
)
fit_rows = pool.iloc[sorted(fit_at)]
validation_rows = pool.iloc[sorted(validation_at)]

features = ["pclass", "sex", "age", "fare", "embarked", "sibsp", "parch", "name"]
train = ml.Batch(X=fit_rows[features], y=fit_rows["survived"])
test = ml.Batch(X=test_rows[features], y=test_rows["survived"])
print(len(train.keys), len(validation_rows), len(test.keys))

recipe = ml.Pipeline(
    problem=ml.BinaryClassification(positive_class=1),
    preprocessors=[
        ml.ColumnGroup(["age", "fare"], [Imputer(strategy="median"), StandardScaler()]),
        ml.ColumnGroup(["pclass"], [StandardScaler()]),
        ml.ColumnGroup(["sex", "embarked"], [ConstantImputer(value="unknown"), OneHotEncoder()]),
        ml.ColumnGroup(["sibsp", "parch"], [FamilySize(), StandardScaler()]),
        ml.ColumnGroup(["name"], [TitleFromName(), RareCategories(min_count=10), OneHotEncoder()]),
    ],
    estimator=LogisticRegression(C=1.0),
    postprocessors=[Threshold(cutoff=0.5)],
)
fit = ml.Trainer(seed=42).fit(recipe, train_data=train)
evaluator = ml.PipelineEvaluator(
    metrics=[binary_accuracy, roc_auc, binary_log_loss, brier_score],
    segments={"class": {"first": "pclass == 1", "second": "pclass == 2", "third": "pclass == 3"}},
)
report = evaluator.evaluate(fit.pipeline, test)
print(report.predictions.fields.loc[[493]].round(5))
print({name: round(score, 5) for name, score in report.metrics.items()})

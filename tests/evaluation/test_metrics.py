import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib import Batch, Predictions
from machine_learning_lib.evaluation import evaluate, metric_definitions
from machine_learning_lib.registry import Registry
from machine_learning_lib.types import ComponentSpec


def _specs(*names):
    return tuple(ComponentSpec(name) for name in names)


def test_weighted_regression_uses_final_values_and_keeps_signed_targets():
    keys = pd.Index([9, 2, 6, 4])
    batch = Batch(
        pd.DataFrame(index=keys),
        pd.Series([-1.5, 1.5, 3, 0], index=keys),
        pd.Series([2, 1, 1, 0], index=keys),
    )
    predictions = Predictions(
        pd.DataFrame({"raw_value": 0, "value": [-1, 3, 2, 100]}, index=keys)
    )
    metrics = _specs("mae", "mse", "rmse", "r2", "mape")
    report = evaluate(batch, predictions, metrics)
    assert report.scalars == pytest.approx(
        {
            "mae": 3.5 / 4,
            "mse": 3.75 / 4,
            "rmse": math.sqrt(3.75 / 4),
            "r2": 1 - 3.75 / (2 * (-1.5 - 0.375) ** 2 + 1.125**2 + 2.625**2),
            "mape": (2 / 3 + 1 + 1 / 3) / 4,
        }
    )
    unweighted = evaluate(replace(batch, sample_weight=None), predictions, metrics)
    assert unweighted.undefined == {"mape": "zero target"}
    assert unweighted.scalars["mae"] == pytest.approx(103 / 4)


def test_constant_target_and_invalid_numeric_fields():
    batch = Batch(pd.DataFrame(index=[0, 1]), pd.Series([0, 0], dtype="uint8"))
    predictions = Predictions(pd.DataFrame({"value": [1, 3]}, dtype="uint8"))
    report = evaluate(batch, predictions, _specs("r2", "mae"))
    assert report.scalars == {"mae": 2}
    assert report.undefined == {"r2": "constant target"}
    for value in (np.inf, np.nan, "bad"):
        invalid = Predictions(pd.DataFrame({"value": [1, value]}))
        with pytest.raises(ValueError, match="finite numeric"):
            evaluate(batch, invalid, _specs("mse"))


def test_weighted_class_metrics_follow_explicit_order_including_ties():
    keys = pd.Index([5, 2, 8])
    batch = Batch(
        pd.DataFrame(index=keys),
        pd.Series(["z", "a", "b"], index=keys),
        pd.Series([2, 1, 3], index=keys),
    )
    matrix = pd.DataFrame(
        [[0.5, 0.5, 0], [0.7, 0.25, 0.05], [0.2, 0.2, 0.6]],
        index=keys,
        columns=["z", "a", "b"],
    )
    predictions = Predictions(pd.DataFrame({"label": "a"}, index=keys), matrix)
    metrics = _specs("accuracy", "log_loss", "macro_f1", "multiclass_brier_score")
    report = evaluate(batch, predictions, metrics)
    assert report.scalars == pytest.approx(
        {
            "accuracy": 5 / 6,
            "log_loss": -(2 * math.log(0.5) + math.log(0.25) + 3 * math.log(0.6)) / 6,
            "macro_f1": (4 / 5 + 0 + 1) / 3,
            "multiclass_brier_score": (2 * 0.5 + 1.055 + 3 * 0.24) / 6,
        }
    )
    reordered = Predictions(predictions.fields, matrix[["a", "z", "b"]])
    other = evaluate(batch, reordered, metrics)
    assert other.scalars["accuracy"] == pytest.approx(3 / 6)
    assert other.scalars["log_loss"] == pytest.approx(report.scalars["log_loss"])


def test_unknown_class_corrupt_matrix_and_misalignment_are_errors():
    batch = Batch(pd.DataFrame(index=[0]), pd.Series([2]))
    columns = [3, 1, 2]
    fields = pd.DataFrame(index=batch.keys)
    metrics = _specs("log_loss")
    for probs in [[1.1, -0.1, 0], [0.1, 0.1, 0.1], [1, 0, np.nan]]:
        with pytest.raises(ValueError, match="probabilities"):
            evaluate(batch, Predictions(fields, pd.DataFrame([probs], columns=columns)), metrics)
    with pytest.raises(ValueError, match="Missing prediction field probabilities"):
        evaluate(batch, Predictions(fields), metrics)
    predictions = Predictions(fields, pd.DataFrame([[0, 0, 1]], columns=columns))
    with pytest.raises(ValueError, match="class"):
        evaluate(replace(batch, y=pd.Series([99])), predictions, metrics)
    with pytest.raises(ValueError, match="keys in order"):
        evaluate(batch, Predictions(pd.DataFrame(index=[1])), metrics)
    assert evaluate(batch, predictions, metrics).scalars == {"log_loss": 0}


def test_policy_evidence_is_versioned_and_serializable_without_segment_settings():
    metrics = _specs("recall_at_1pct_fpr", "auc_pr")
    definitions = metric_definitions(metrics, Registry())
    json.dumps(definitions, allow_nan=False)
    recall = definitions["recall_at_1pct_fpr"]
    assert recall["version"] == 1
    assert recall["policy"] == "nearest"
    assert recall["target_fpr"] == 0.01
    assert recall["threshold_rule"] == ">="
    assert recall["tie_break"] == "highest_recall"
    assert recall["inputs"] == ["probability"]
    assert recall["direction"] == "max"
    assert definitions["auc_pr"]["version"] == 1


def test_bias_and_wape_by_hand():
    from machine_learning_lib.evaluation import metrics

    actual, forecast = pd.Series([4.0, 0.0, 6.0, 10.0]), pd.Series([3.0, 0.0, 5.0, 8.0])
    assert metrics.bias(actual, forecast) == pytest.approx(16 / 20 - 1)
    assert metrics.wape(actual, forecast) == pytest.approx(4 / 20)
    found = metric_definitions(_specs("bias", "wape"), Registry())
    assert found["bias"] == {"component": "bias", "inputs": ["value"], "direction": None, "unit": "fraction", "version": 1}
    assert found["wape"]["direction"] == "min"


@pytest.mark.parametrize("name", ["bias", "wape"])
def test_bias_and_wape_need_rows_and_an_answer_that_adds_up(name):
    from machine_learning_lib.evaluation import metrics

    keys = pd.Index(["a", "b"])
    batch = Batch(pd.DataFrame(index=keys), pd.Series([0.0, 0.0], index=keys))
    report = evaluate(batch, Predictions(pd.DataFrame({"value": [1.0, 2.0]}, index=keys)), _specs(name, "mae"))
    assert report.undefined == {name: "the answer adds up to zero"} and list(report.scalars) == ["mae"]
    with pytest.raises(metrics.UndefinedMetric, match="no rows"):
        getattr(metrics, name)(pd.Series([], dtype=float), pd.Series([], dtype=float))


@pytest.mark.parametrize("name", ["bias", "wape"])
def test_bias_and_wape_need_an_answer_that_adds_up_to_more_than_zero(name):
    from machine_learning_lib.evaluation import metrics

    with pytest.raises(metrics.UndefinedMetric, match="the answer adds up to less than zero"):
        getattr(metrics, name)(pd.Series([-2.0, 1.0]), pd.Series([1.0, 1.0]))

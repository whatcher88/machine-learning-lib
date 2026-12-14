import pandas as pd
import pytest

from machine_learning_lib import Batch, Predictions
from machine_learning_lib.evaluation import evaluate
from machine_learning_lib.types import ComponentSpec

METRICS = tuple(ComponentSpec(name) for name in ("recall_at_1pct_fpr", "auc_pr", "roc_auc"))


def _score(y, p, w):
    batch = Batch(pd.DataFrame(index=range(len(y))), pd.Series(y), pd.Series(w))
    predictions = Predictions(pd.DataFrame({"probability": p}))
    return evaluate(batch, predictions, METRICS, positive_class="Y")


def test_weighted_nearest_can_exceed_target_and_take_all_positives_at_that_rate():
    report = _score(
        ["N", "Y", "Y", "N", "Y"],
        [0.9, 0.9, 0.8, 0.7, 0.6],
        [1.5, 2, 4, 98.5, 4],
    )
    # The tied top rows move together, then the 0.8 row increases recall at the same FPR.
    assert report.scalars == pytest.approx(
        {
            "recall_at_1pct_fpr": 0.6,
            "auc_pr": 0.2 * 2 / 3.5 + 0.4 * 6 / 7.5 + 0.4 * 10 / 110,
            "roc_auc": (2 * (98.5 + 0.75) + 4 * 98.5) / 1000,
        }
    )
    point = report.tables["operating_points"].iloc[0]
    assert point.metric == "recall_at_1pct_fpr"
    assert point.policy == "nearest"
    assert point.version == 1
    assert point.threshold == 0.8
    assert point.achieved_fpr == 0.015
    assert point.target_fpr == 0.01
    assert point.action_share == pytest.approx(7.5 / 110)
    assert point.missed_value == 4
    assert point.positive_rows == 3
    assert point.negative_rows == 2
    assert point.action_rows == 3


def test_nearest_considers_no_actions_and_does_not_split_tied_scores():
    report = _score(["Y", "N"], [1.0, 1.0], [1, 1])
    point = report.tables["operating_points"].iloc[0]
    assert report.scalars == {"recall_at_1pct_fpr": 0, "auc_pr": 0.5, "roc_auc": 0.5}
    assert point.threshold > 1
    assert point.achieved_fpr == 0
    assert point.action_rows == 0


def test_no_positive_or_negative_weight_is_explicit():
    report = _score(["Y", "N"], [0.1, 0.9], [0, 1])
    assert report.scalars == {}
    assert set(report.undefined.values()) == {"no positives"}
    assert report.tables["operating_points"].iloc[0].positive_rows == 1
    report = _score(["Y", "N"], [0.1, 0.9], [1, 0])
    assert report.scalars == {"auc_pr": 1}
    assert report.undefined == {"recall_at_1pct_fpr": "no negatives", "roc_auc": "no negatives"}
    assert pd.isna(report.tables["operating_points"].iloc[0].threshold)


@pytest.mark.parametrize("name", ["brier_score", "auc_pr", "roc_auc", "recall_at_1pct_fpr"])
def test_binary_metrics_validate_probabilities_and_target_domain(name):
    batch = Batch(pd.DataFrame(index=[0, 1]), pd.Series(["Y", "N"]))
    metrics = (ComponentSpec(name),)
    with pytest.raises(ValueError, match="probabilities"):
        evaluate(
            batch, Predictions(pd.DataFrame({"probability": [0, 1.2]})), metrics, positive_class="Y"
        )
    with pytest.raises(ValueError, match="binary"):
        evaluate(batch, Predictions(pd.DataFrame({"probability": [0, 1]})), metrics)

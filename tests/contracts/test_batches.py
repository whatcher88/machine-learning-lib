from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import pytest

from machine_learning_lib import Batch, Predictions


def test_frozen_membership_and_label_cutoffs(example_request, example_expected, example_batches):
    spec = example_request.dataset
    rows = pd.read_parquet(spec.uri).set_index("id")
    keys = [key for batch in example_batches.values() for key in batch.keys]
    assert sorted(keys + example_expected["excluded"]) == sorted(rows.index)
    assert set(example_batches["train"].y) == {0, 1}
    horizon = timedelta(days=spec.horizon_days)
    for role, excluded, cutoff in [
        ("train", "r06", date.fromisoformat(spec.validation_start)),
        ("validation", "r10", date(2026, 1, 11)),
    ]:
        assert rows.loc[example_batches[role].keys, "day"].max() + horizon < cutoff
        assert rows.loc[excluded, "day"] + horizon == cutoff


def test_transform_and_hand_checked_metric(
    example_components, example_request, example_expected, example_batches, example_predictions,
):
    transform, evaluator = example_components
    batch = example_batches["test"]
    assert tuple(batch.X.columns) == example_request.dataset.features
    assert batch.inference_context is None
    step = transform(**example_request.pipeline.postprocessors[0].parameters)
    enriched = step.transform(example_predictions, batch.inference_context)
    enriched.check_keys(batch)
    assert enriched.probability.equals(example_predictions.probability)
    assert enriched.value.tolist() == example_expected["predictions"]["value"]
    assert batch.context["units"].tolist() == [0, 1, 3, 1]
    report = evaluator().evaluate(batch, enriched)
    assert report.counts == {"rows": 4}
    assert report.scalars["units_mae"] == example_expected["units_mae"] == 0.75
    with pytest.raises(ValueError, match="keys"):
        evaluator().evaluate(batch, Predictions(enriched.fields.iloc[::-1]))


def test_reject_duplicate_keys_and_misalignment(example_batches, example_predictions):
    batch = example_batches["test"]
    with pytest.raises(ValueError, match="unique"):
        Batch(X=batch.X.iloc[[0, 0]])
    with pytest.raises(ValueError, match="unique"):
        Predictions(example_predictions.fields.iloc[[0, 0]])
    with pytest.raises(ValueError, match="keys"):
        replace(batch, y=batch.y.iloc[::-1])
    with pytest.raises(ValueError, match="keys"):
        replace(batch, sample_weight=batch.y.iloc[:-1])
    with pytest.raises(ValueError, match="keys"):
        replace(batch, context=batch.context.iloc[::-1])
    with pytest.raises(ValueError, match="keys"):
        Predictions(example_predictions.fields.iloc[:-1]).check_keys(batch)


@pytest.mark.parametrize("field", ["X", "context", "inference_context"])
def test_reject_a_series_where_a_table_is_required(example_batches, field):
    batch = example_batches["test"]
    column = batch.context["units"]
    with pytest.raises(TypeError, match=rf"{field} must be a DataFrame.*\[\['units'\]\]"):
        replace(batch, **{field: column})


def test_accept_a_one_column_table_as_context(example_batches):
    batch = example_batches["test"]
    assert replace(batch, context=batch.context[["units"]]).context.columns.tolist() == ["units"]

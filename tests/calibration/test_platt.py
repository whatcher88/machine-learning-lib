"""Held-out sigmoid calibration with explicit positive-class and routing contracts."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from machine_learning_lib import Batch, Calibrator
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.pipeline.calibrators import Platt
from machine_learning_lib.pipeline.factory import pipeline_class
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, TrainerSpec


def batch(prefix, signal, labels, groups=None):
    keys = pd.Index([f"{prefix}-{i}" for i in range(len(signal))], name="id")
    return Batch(
        pd.DataFrame({"signal": signal}, index=keys),
        pd.Series(labels, index=keys).map({1: "accept", 0: "reject"}),
        inference_context=pd.DataFrame({"unused": -1, "group": groups}, index=keys),
    )


TRAIN = batch("fit", [-2, -1, 1, 2], [0, 0, 1, 1])
CALIBRATION = batch(
    "cal",
    [-1, -1, 1, 1] * 2 + [0] * 8,
    [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1],
    pd.Categorical(["a"] * 4 + ["b"] * 4 + ["c"] * 3 + ["d"] * 3 + [None, None]),
)
GROUPED = PipelineSpec(
    ComponentSpec("fixed_score"),
    calibration=ComponentSpec(
        "platt",
        {"scope": "by_dimension", "dimension": "group", "min_positives": 2, "min_negatives": 2},
    ),
    inference_context=("unused", "group"),
    classes=("accept", "reject"),
    positive_class="accept",
)
POLICY = TrainerSpec(42, "brier", "min")


def test_grouped_fit_fallback_and_reload(synthetic_registry, memory_files):
    model = build_pipeline(GROUPED, registry=synthetic_registry)
    Trainer(POLICY).fit_in_place(model, TRAIN, calibration=CALIBRATION)
    assert model.estimator.training_keys.equals(TRAIN.keys)
    assert model.schema["inference_context"] == ("unused", "group")
    assert model.output_schema.calibrated and model.output_schema.positive_class == "accept"
    state = model.calibrator.state
    assert state["global"]["positives"] == state["global"]["negatives"] == 8
    assert state["missing_rows"] == 2
    counts = {
        g["value"]: (g["positives"], g["negatives"], g.get("fallback"))
        for g in state["groups"]
    }
    assert counts == {
        "a": (2, 2, None), "b": (2, 2, None), "c": (1, 2, "sparse"), "d": (2, 1, "sparse"),
    }

    # Both eligible groups have an exact smoothed solution. Their slopes have opposite signs.
    context = pd.DataFrame(
        {"unused": 0, "group": pd.Categorical(["b", None, "a", "c", "d", "new", "a"])},
        index=[7, 2, 9, 1, 0, 5, 4],
    )
    X = pd.DataFrame({"signal": [1, 1, 1, -1, 1, 1, -1]}, index=context.index)
    result = model.predict(X, context=context)
    assert result.keys.equals(X.index)
    assert result.fields.score.equals(X.signal)
    assert result.probability.tolist() == pytest.approx([0.25, 0.5, 0.75, 0.5, 0.5, 0.5, 0.25])
    counts = {"sparse": 2, "unseen": 1, "missing": 1}
    assert model.calibrator.fallback_counts == counts
    model.save(memory_files)
    restored = load_pipeline(memory_files, registry=synthetic_registry)
    assert restored.calibrator.fallback_counts == {}
    assert restored.calibrator.state == state
    assert restored.calibrator.context_fields == ("group",)
    assert restored.calibrator.min_negatives == restored.calibrator.min_positives == 2
    actual = restored.predict(X, context=context)
    pd.testing.assert_frame_equal(actual.fields, result.fields, check_exact=True)
    assert restored.calibrator.fallback_counts == counts
    restored.predict(X, context=context.assign(group="a"))
    assert restored.calibrator.fallback_counts == {}
    assert model.calibrator.fallback_counts == counts
    for invalid in (None, context[["unused"]], context.assign(outcome=1), context.iloc[:, ::-1]):
        with pytest.raises(ValueError, match="inference context"):
            restored.predict(X, context=invalid)


def test_independent_global_mapping_and_positive_first_probability(memory_files):
    spec = replace(
        GROUPED,
        estimator=ComponentSpec("logistic_regression"),
        calibration=ComponentSpec("platt"),
        inference_context=(),
    )
    model = build_pipeline(spec)
    with pytest.raises(ValueError, match="uncalibrated score"):
        pipeline_class("binary", model.estimator.capabilities, calibration=Calibrator)
    trainer = Trainer(POLICY)
    trainer.fit_in_place(model, TRAIN, calibration=CALIBRATION)
    other = build_pipeline(spec)
    changed = CALIBRATION.X.signal.gt(0).map({True: "accept", False: "reject"})
    trainer.fit_in_place(other, TRAIN, calibration=replace(CALIBRATION, y=changed))
    X = pd.DataFrame({"signal": [-1, 1]}, index=[2, 1])
    result = model.predict(X)
    assert model.output_schema.fields == ("probability", "raw_probability")
    assert result.fields.raw_probability.iloc[0] < 0.5 < result.fields.raw_probability.iloc[1]
    assert result.probability.tolist() == pytest.approx([0.5, 0.5])
    assert other.calibrator.state != model.calibrator.state
    assert other.predict(X).probability.iloc[0] < 0.5 < other.predict(X).probability.iloc[1]
    pd.testing.assert_series_equal(
        other.predict(X).fields.raw_probability, result.fields.raw_probability
    )
    model.save(memory_files)
    pd.testing.assert_frame_equal(
        load_pipeline(memory_files).predict(X).fields, result.fields, check_exact=True
    )


def test_grouped_calibration_requires_declared_inference_data(synthetic_registry):
    with pytest.raises(ValueError, match="calibrator context"):
        build_pipeline(replace(GROUPED, inference_context=()), registry=synthetic_registry)
    model = build_pipeline(GROUPED, registry=synthetic_registry)
    # Evaluation context must never supply a missing inference dimension.
    data = replace(CALIBRATION, context=CALIBRATION.inference_context, inference_context=None)
    with pytest.raises(ValueError, match="calibrator context"):
        Trainer(POLICY).fit_in_place(model, TRAIN, calibration=data)


@pytest.mark.parametrize("labels", [[1, 1], [0, 0], [0, 2], [1, np.nan]])
def test_global_requires_both_classes(labels):
    with pytest.raises(ValueError, match="both classes"):
        Platt().fit(pd.Series([1, 2]), pd.Series(labels))


@pytest.mark.parametrize(
    "params",
    [{"scope": "by_dimension"}, {"dimension": "group"}, {"fallback": "identity"},
     {"min_positives": 0}, {"min_negatives": True}],
)
def test_invalid_routing_policy(params):
    with pytest.raises(ValueError):
        Platt(**params)


def test_input_alignment_and_typed_group_keys(memory_files):
    scores = pd.Series([-1.0, 1.0, -1.0, 1.0])
    context = pd.DataFrame({"group": [1, 1, "1", "1"]})
    labels = pd.Series([0, 1, 1, 0])
    model = Platt("by_dimension", "group")
    with pytest.raises(ValueError, match="aligned"):
        model.fit(scores, labels.iloc[::-1], context=context)
    with pytest.raises(ValueError, match="aligned"):
        model.fit(scores, labels, context=context.iloc[::-1])
    with pytest.raises(ValueError, match="finite"):
        model.fit(scores * np.inf, labels, context=context)
    model.fit(scores, labels, context=context)
    model.save(memory_files)
    restored = Platt("by_dimension", "group")
    restored.restore(memory_files)
    actual = restored.transform(pd.Series([1, 1]), context=pd.DataFrame({"group": [1, "1"]}))
    assert actual.tolist() == pytest.approx([2 / 3, 1 / 3])


def test_calibration_policy_must_match_saved_state(memory_files):
    stage = Platt("by_dimension", "region", min_positives=3)
    stage.fit(pd.Series([-1, 1]), pd.Series([0, 1]), context=pd.DataFrame({"region": ["a", "a"]}))
    stage.save(memory_files)
    with pytest.raises(ValueError, match="Calibration policy"):
        Platt("by_dimension", "region").restore(memory_files)


def test_grouped_and_global_brier_on_same_validation_rows_after_sampling(synthetic_registry):
    train = batch("fit", [-5, -4, -3, -2, -1, 1], [0, 0, 0, 0, 0, 1])
    calibration = batch(
        "cal", [-1, -1, 1, 1] * 2 + [0], [0, 0, 1, 1, 1, 1, 0, 0, 0],
        ["a"] * 4 + ["b"] * 4 + [None],
    )
    validation = batch("later", [1, -1, 1, -1], [1, 1, 0, 0], ["a", "b", "b", "a"])
    trainer = Trainer(replace(POLICY, sampling=ComponentSpec("random_under")))
    errors = {}
    for name, settings in {"grouped": GROUPED.calibration, "global": ComponentSpec("platt")}.items():
        model = build_pipeline(replace(GROUPED, calibration=settings), registry=synthetic_registry)
        trainer.fit_in_place(model, train, calibration=calibration)
        assert len(model.estimator.training_keys) == 2
        support = model.calibrator.state["global"]
        assert (support["positives"], support["negatives"]) == (4, 5)
        result = model.predict(validation.X, context=validation.inference_context)
        errors[name] = (result.probability - validation.y.eq("accept")).pow(2)
    for index in (validation.keys, validation.keys[[0, 3]], validation.keys[[1, 2]]):
        assert errors["grouped"].loc[index].mean() == pytest.approx(0.0625)
        assert errors["global"].loc[index].mean() > 0.25


@pytest.mark.parametrize(
    "scores,expected",
    [([-1e-310, 1e-310], [0.0, 0.5, 1.0]), ([1e-310, 1e-310], [0.5, 0.5, 0.5])],
)
def test_finite_extreme_scores_and_constant_training_margins(scores, expected):
    model = Platt().fit(pd.Series(scores), pd.Series([0, 1]))
    actual = model.transform(pd.Series([-1e308, 0.0, 1e308]))
    assert actual.tolist() == pytest.approx(expected)

"""Compare policies on subsequent validation dates from one frozen partition plan."""

from dataclasses import replace
from datetime import date, timedelta

import pandas as pd
import pytest

from machine_learning_lib.data import load_dataset
from machine_learning_lib.pipeline import build_pipeline, load_pipeline
from machine_learning_lib.training import Trainer
from machine_learning_lib.types import ComponentSpec, PipelineSpec, TrainerSpec


def _snapshot():
    rows = []
    for number in range(1, 16):
        day = date(2026, 1, number)
        # Later forecasts have twice the exposure. No later outcome participates in fitting.
        size = 2 if number >= 11 else 1
        for item, (group, route) in enumerate([("x", "a"), ("y", "b"), ("x", "b"), ("y", "a")]):
            delayed = number == 8
            rows.append({
                "day": day, "item": item, "signal": 0.0, "group": group, "route": route,
                "exposure": (2 if route == "a" else 1) * size,
                "label": "accept" if item < 2 else "reject",
                "actual": 9999 if delayed else size * (1 if group == "x" else 4),
                "available": date(2026, 1, 11) if delayed else day + timedelta(days=1),
            })
    return pd.DataFrame(rows).sample(frac=1, random_state=17)


@pytest.fixture
def data(example_request):
    spec = replace(
        example_request.dataset,
        source="frame",
        key=("day", "item"),
        features=("signal",),
        context=("actual",),
        inference_context=("exposure", "group", "route"),
        outcomes=("label", "actual"),
        label_column="label",
        label_kind="class",
        label_condition=None,
        availability_column="available",
        validation_start="2026-01-11",
        train_period="day < '2026-01-15'",
        test_period="day >= '2026-01-15'",
        outcomes_through="2026-01-16",
    )
    return load_dataset(spec, frame=_snapshot(), calibration_days=3, correction_days=3)


def recipe(policy):
    steps = [ComponentSpec("frozen_forecast")]
    if policy != "identity":
        params = {"observed_field": "actual", "min_rows": 4}
        if policy == "grouped":
            params["group_by"] = "group"
        steps.append(ComponentSpec("unit_bias", params))
    return PipelineSpec(
        ComponentSpec("fixed_score"),
        postprocessors=tuple(steps),
        calibration=ComponentSpec("platt", {"scope": "by_dimension", "dimension": "group"}),
        inference_context=("exposure", "group", "route"),
        positive_class="accept",
        units="units",
    )


def fit(policy, data, registry):
    model = build_pipeline(recipe(policy), registry=registry)
    parts = data.training_data()
    Trainer(TrainerSpec(42, "mae", "min")).fit_in_place(
        model,
        parts.train,
        calibration=parts.calibration,
        correction=parts.correction if policy != "identity" else None,
    )
    return model


def test_mature_frozen_forecasts_and_prospective_errors(data, synthetic_registry):
    dates = {
        role: {day.day for day, _ in keys}
        for role, keys in data.manifest.partitions.items()
    }
    # Day 8 observations mature exactly at validation start, hence too late for correction.
    assert dates == {
        "train": {1}, "calibration": {3, 4, 5}, "correction": {7, 9},
        "validation": {11, 12, 13}, "test": {15},
    }
    assert data.manifest.excluded_counts["correction"] == 8
    later = data.scoring_data("validation")
    predictions = {}
    for policy in ("identity", "global", "grouped"):
        model = fit(policy, data, synthetic_registry)
        assert model.estimator.training_keys.equals(data.batches["train"].keys)
        assert model.calibrator.state["global"]["positives"] == 6
        result = model.predict(later.X, context=later.inference_context)
        assert result.keys.equals(later.keys)
        assert result.fields.raw_units.eq(4).all()
        if policy == "identity":
            assert "units" not in result.fields
        else:
            correction = model.postprocessors[1]
            assert correction.state["global"] == {
                "rows": 8, "forecast": 16, "observed": 20, "factor": 1.25,
            }
            pd.testing.assert_frame_equal(
                result.fields.drop(columns="units"), predictions["identity"], check_exact=True
            )
        predictions[policy] = result.fields

    # A matched aggregate total can still hide high row errors and opposite group biases.
    for policy, expected in {
        "identity": (-1, 3, {"x": 8, "y": 8}),
        "global": (0, 3, {"x": 10, "y": 10}),
        "grouped": (0, 0, {"x": 4, "y": 16}),
    }.items():
        output = "raw_units" if policy == "identity" else "units"
        for _, predicted in predictions[policy][output].groupby(level="day"):
            errors = predicted - later.context.loc[predicted.index, "actual"]
            totals = predicted.groupby(later.inference_context.group).sum()
            assert (errors.mean(), errors.abs().mean(), totals.to_dict()) == expected


def test_saved_assets_and_correction_replay_without_outcomes(
    data, synthetic_registry, memory_files, monkeypatch
):
    model = fit("grouped", data, synthetic_registry)
    model.save(memory_files)
    assert {"postprocessors/0/a.json", "postprocessors/0/b.json"} <= memory_files.members.keys()
    # Simulate a different local bundle. The reader must restore both original assets.
    forecast = type(model.postprocessors[0])
    monkeypatch.setattr(forecast, "__init__", lambda self: setattr(self, "assets", {}))
    restored = load_pipeline(memory_files, registry=synthetic_registry)
    assert restored.schema == model.schema
    test = data.scoring_data("validation")
    X = test.X.iloc[::-1]
    context = test.inference_context.loc[X.index].assign(exposure=3)
    actual = restored.predict(X, context=context)
    assert actual.keys.equals(X.index)
    assert actual.fields.raw_units.tolist() == context.route.map({"a": 3, "b": 6}).tolist()
    factors = context.group.map({"x": 0.5, "y": 2.0})
    assert actual.fields.units.equals(actual.fields.raw_units * factors)
    pd.testing.assert_frame_equal(
        actual.fields, model.predict(X, context=context).fields, check_exact=True
    )
    with pytest.raises(ValueError, match="asset route"):
        restored.predict(X, context=context.assign(route="unknown"))
    with pytest.raises(ValueError, match="match feature keys"):
        restored.predict(X, context=context.iloc[::-1])
    with pytest.raises(ValueError, match="inference context"):
        restored.predict(X, context=context.assign(actual=100))


def test_outcome_not_accepted_at_inference_or_omitted_at_fit(data, synthetic_registry):
    spec = recipe("grouped")
    with pytest.raises(ValueError, match="Observed outcomes"):
        build_pipeline(
            replace(spec, inference_context=spec.inference_context + ("actual",)),
            registry=synthetic_registry,
        )
    parts = data.training_data()
    model = build_pipeline(spec, registry=synthetic_registry)
    with pytest.raises(ValueError, match="Missing observed outcome"):
        Trainer(TrainerSpec(42, "mae", "min")).fit_in_place(
            model,
            parts.train,
            calibration=parts.calibration,
            correction=replace(parts.correction, context=None),
        )


@pytest.mark.parametrize(
    "member",
    ["signal", "calibration/state.json", "postprocessors/0/b.json", "postprocessors/1/state.json"],
)
def test_correction_rejects_swapped_fitted_state(member, data, synthetic_registry, memory_files):
    model = fit("grouped", data, synthetic_registry)
    model.save(memory_files)
    memory_files.members[member] += b" "
    with pytest.raises(ValueError, match="Correction state digest mismatch"):
        load_pipeline(memory_files, registry=synthetic_registry)

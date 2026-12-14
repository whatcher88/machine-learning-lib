"""Stable handoff examples for experiments, ranking and tracking."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import pytest

from machine_learning_lib.tasks.aggregation import headline, summarize
from machine_learning_lib.types import TrainerSpec

EXAMPLE = Path(__file__).parents[1] / "fixtures/experiments/summaries-v1.json"


def test_summary_fixture_matches_runtime_contract():
    examples = json.loads(EXAMPLE.read_text())
    ids = {run["run_id"] for run in examples["runs"]}
    assert len(ids) == len(examples["runs"])
    assert set(examples["expected_ranks"]).isdisjoint(examples["excluded"])
    assert ids == examples["expected_ranks"].keys() | examples["excluded"].keys()
    for run in examples["runs"]:
        key = run["run_id"]
        row = run["headline"]
        if row is None:
            assert key in examples["excluded"]
            continue
        name = row["metric"]
        policy = TrainerSpec(seed=42, optimize=name, direction=row["direction"])
        evidence = examples["evidence"].get(key, {"planned": 1, "test": [row["value"]]})
        scores = {i: {name: score} for i, score in enumerate(evidence["test"])}
        planned = evidence["planned"]
        means, stats = summarize(scores, planned=planned, policy=policy)
        assert means[name] == run["metrics"][f"test/{name}"]
        if "validation" in evidence:
            validation = {k: mean(v) for k, v in evidence["validation"].items()}
            assert run["selected_point"] == min(validation, key=validation.get)
            assert validation[run["selected_point"]] == run["metrics"][f"validation/{name}"]
        actual = headline(
            policy, run["selected_point"], run["metrics"], planned, stats[name]["std"]
        )
        assert asdict(replace(actual, comparability_key=row["comparability_key"])) == row


def test_incomplete_fixture_cannot_produce_a_score():
    evidence = json.loads(EXAMPLE.read_text())["evidence"]["partial"]
    scores = {i: {"units_mae": score} for i, score in enumerate(evidence["test"])}
    policy = TrainerSpec(seed=42, optimize="units_mae", direction="min")
    with pytest.raises(ValueError, match="Expected all 2 folds"):
        summarize(scores, planned=evidence["planned"], policy=policy)


@pytest.mark.parametrize("field", ["primary", "tie"])
@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), float("-inf")])
def test_primary_and_tie_break_must_be_complete(field, value):
    policy = TrainerSpec(seed=42, optimize="primary", direction="max", tie_break=("tie",))
    first = {"primary": 0.8, "tie": 0.6}
    with pytest.raises(ValueError, match=f"finite scores for {field}"):
        summarize({0: first, 1: {**first, field: value}}, planned=2, policy=policy)


def test_partial_diagnostic_is_excluded_from_decision_metrics():
    policy = TrainerSpec(seed=42, optimize="primary", direction="max", tie_break=("tie",))
    means, stats = summarize(
        {0: {"primary": 0.8, "tie": 0.6, "diagnostic": 0.5}, 1: {"primary": 0.6, "tie": 0.8}},
        planned=2,
        policy=policy,
    )
    assert means == {"primary": 0.7, "tie": 0.7}
    assert stats["diagnostic"] == {"std": None, "valid_folds": 1}

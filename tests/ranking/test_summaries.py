"""Adapt the contract examples to normal reservations and worker results."""

import json
from copy import deepcopy
from dataclasses import replace
from math import nextafter
from pathlib import Path

import pandas as pd
import pytest

from machine_learning_lib.ranking import fail, freeze, persist, reserve, standings
from machine_learning_lib.types import Headline, TaskResult

EXAMPLE = Path(__file__).parents[1] / "fixtures/experiments/summaries-v1.json"


def _attempt(db, reference, plan, run, evidence, group):
    # Only this adapter understands the synthetic group labels. Use an independent
    # planned population and supply one observation per measured fit.
    run_id = run["run_id"]
    plan = deepcopy(plan)
    plan.update(request_id=run["request_id"], task=run["task"])
    plan["leaderboard"]["enabled"] = run["log_to_leaderboard"]
    rows = len(plan["partitions"]["partitions"]["test"])
    score = run["headline"]
    headline = Headline(**score) if score else None
    if headline:
        if headline.comparability_key != group:
            plan["fingerprints"]["scoring"] = "0" * 64
        headline = replace(headline, comparability_key=None)
    tables = {}
    count = 1
    if evidence:
        plan["options"]["parameters"] = {"folds": evidence["planned"]}
        plan["partitions"]["folds"] = [{}] * evidence["planned"]
    if evidence and run["status"] == "completed":
        count = len(evidence["test"])
        metric = headline.metric if headline else "units_mae"
        val = evidence.get("validation", {}).get(
            run["selected_point"], [run["metrics"][f"validation/{metric}"]] * count
        )
        tables["folds"] = pd.DataFrame(
            {
                "fold": range(count),
                "point_id": run["selected_point"],
                "test_rows": rows,
                f"test/{metric}": evidence["test"],
                f"validation/{metric}": val,
            }
        )
    reserve(
        db,
        reference,
        plan,
        agent=run["agent"],
        run_id=run_id,
        retry_of="first-try" if run_id == "retry" else None,
    )
    if run["status"] == "failed":
        fail(db, run_id, cost=1)
        return
    result = TaskResult(
        run["metrics"],
        tables,
        {"counts": {"rows": rows}},
        selected_point=run["selected_point"],
        headline=headline,
    )
    persist(
        db,
        reference,
        plan,
        run_id,
        result,
        scoring_fingerprints=[plan["fingerprints"]["scoring"]] * count,
        cost=2,
    )


def test_contract_summaries_in_duckdb(database, reference, plan):
    sample = json.loads(EXAMPLE.read_text())
    with database() as db:
        for run in sample["runs"]:
            source = "retry" if run["run_id"] == "first-try" else run["run_id"]
            _attempt(
                db,
                reference,
                plan,
                run,
                sample["evidence"].get(source),
                sample["reference"]["comparability_key"],
            )
    with database(write=False) as db:
        board = standings(db, "units", 1)
        assert board.baseline_run_id == "baseline"
        assert board.comparability_key != sample["reference"]["comparability_key"]
        assert {e["run_id"]: e["rank"] for e in board.entries if e["rank"]} == sample[
            "expected_ranks"
        ]
        assert {e["run_id"]: e["reason"] for e in board.entries if not e["rank"]} == sample[
            "excluded"
        ]
        assert [e["run_id"] for e in board.entries[:3]] == ["baseline", "cv", "retry"]
        assert [
            (a["agent"], a["rank"], a["run_id"], a["attempts"], a["cost"]) for a in board.agents
        ] == [("a", 1, "baseline", 3, 5), ("b", 2, "cv", 4, 8)]
        assert board.entries[2]["headline"]["std"] == sample["runs"][3]["headline"]["std"]
        assert board.entries[2]["selected_point"] == "trial_7"
        cv = standings(db, "units", 1, task="cross_validation")
        assert cv.entries[0]["run_id"] == "cv"
        assert cv.entries[0]["rank"] == 1
        assert len(cv.entries) == 3


@pytest.mark.parametrize("direction,tie", [("max", "min"), ("min", "max")])
def test_precision_mixed_directions_and_separate_agent_ranks(
    database, config, plan, direction, tie
):
    plan["trainer"].update(direction=direction, tie_break=["secondary"])
    definitions = plan["metric_definitions"]
    definitions["units_mae"]["direction"] = direction
    definitions["secondary"] = {**definitions["units_mae"], "direction": tie}
    reference = freeze(config, plan)
    better = 1 if direction == "max" else -1
    examples = [
        ("c", "two", 1.0, 1.0),
        ("b", "one", 1.0, 1.0 - better),
        ("d", "three", 1.0, 1.0 - better),
        ("a", "one", nextafter(1.0, 1 + better), 1.0 + better),
    ]
    with database() as db:
        for key, agent, primary, secondary in examples:
            plan["request_id"] = key
            reserve(db, reference, plan, agent=agent, run_id=key)
            result = TaskResult(
                {"test/units_mae": primary, "test/secondary": secondary},
                diagnostics={"counts": {"rows": 4}},
                selected_point="train",
                headline=Headline("units_mae", primary, direction, "train", "single", 1, None),
            )
            persist(db, reference, plan, key, result, scoring_fingerprints=[reference.scoring])
        board = standings(db, "units", 1)
        assert [(r["run_id"], r["rank"]) for r in board.entries] == [
            ("a", 1),
            ("b", 2),
            ("d", 2),
            ("c", 4),
        ]
        assert [(r["run_id"], r["rank"]) for r in board.agents] == [("a", 1), ("d", 2), ("c", 3)]

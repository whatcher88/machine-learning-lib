"""A reservation and the matching store change must commit or roll back together."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from machine_learning_lib.ranking import (
    check_budget,
    fail,
    freeze,
    load_reference,
    persist,
    reserve,
    standings,
)
from machine_learning_lib.types import Headline, TaskResult


@pytest.fixture
def result():
    return TaskResult(
        {"test/units_mae": 0.5},
        diagnostics={"counts": {"rows": 4}},
        selected_point="train",
        headline=Headline("units_mae", 0.5, "min", "train", "single", 1, None),
    )


def test_workers_share_one_atomic_budget_and_reconnect(tmp_path, config, plan):
    config["budget"]["runs_per_agent"] = 1
    code = """
import json, sys
from pathlib import Path
from machine_learning_lib.ranking import freeze, reserve
from machine_learning_lib.results._database import connection
config, plan = json.load(sys.stdin)
ref = freeze(config, plan)
worker = sys.argv[2]
with connection(Path(sys.argv[1]), "example", write=True) as db:
    same = reserve(db, ref, plan, agent="shared", run_id="same-" + worker)
    plan["request_id"] = worker
    try:
        other = reserve(db, ref, plan, agent="distinct", run_id="other-" + worker)
    except ValueError as exc:
        if "budget exhausted" not in str(exc):
            raise
        other = None
print(json.dumps([same, other]))
"""

    def submit(index):
        job = subprocess.run(
            [
                sys.executable,
                "-I",
                "-W",
                "error",
                "-c",
                code,
                str(tmp_path / "client.db"),
                str(index),
            ],
            input=json.dumps([config, plan]),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert job.returncode == 0, job.stderr
        return json.loads(job.stdout)

    with ThreadPoolExecutor(max_workers=3) as executor:
        attempts = list(executor.map(submit, range(3)))
    assert len({run_id for (run_id, _), _ in attempts}) == 1
    assert sum(acquired for (_, acquired), _ in attempts) == 1
    assert sum(other is not None for _, other in attempts) == 1


def test_board_accepts_its_backend_or_any(config, plan):
    remote = {**plan, "backend": "sagemaker"}
    for backend, rejected in [("sagemaker", plan), ("any", None)]:
        config["budget"] = {"backend": backend, "seconds_per_run": 300}
        reference = freeze(config, plan)
        for request in (plan, remote):
            if request is rejected:
                with pytest.raises(ValueError, match="Backend"):
                    check_budget(None, reference, request, agent="a")
            else:
                assert check_budget(None, reference, request, agent="a") is None
        # Workers in SageMaker cannot see each other's attempts, so a run cap would not hold.
        config["budget"]["runs_per_agent"] = 1
        with pytest.raises(ValueError, match="shared store"):
            freeze(config, plan)


def test_validation_replay_failed_attempt_and_retry(database, config, plan):
    config["budget"]["runs_per_agent"] = 2
    reference = freeze(config, plan)
    assert check_budget(None, reference, plan, agent="a") is None
    with database() as db:
        assert check_budget(db, reference, plan, agent="a") is None
        assert not db.execute(
            "SELECT * FROM duckdb_tables() WHERE table_name LIKE 'ranking_%'"
        ).fetchall()
        with pytest.raises(ValueError, match="Backend"):
            check_budget(db, reference, {**plan, "backend": "sagemaker"}, agent="a")
        assert reserve(db, reference, plan, agent="a", run_id="one") == ("one", True)
        assert reserve(db, reference, plan, agent="a", run_id="race") == ("one", False)
        with pytest.raises(ValueError, match="failed attempt"):
            reserve(db, reference, plan, agent="a", run_id="two", retry_of="one")
        fail(db, "one", seconds=12, cost=2)
        fail(db, "one", seconds=12, cost=2)
        assert reserve(db, reference, plan, agent="a", run_id="race") == ("one", False)
        assert reserve(db, reference, plan, agent="a", run_id="two", retry_of="one") == (
            "two",
            True,
        )
        assert reserve(db, reference, plan, agent="a", run_id="race", retry_of="one") == (
            "two",
            False,
        )
        fail(db, "two", cost=4)
        assert check_budget(db, reference, plan, agent="a") == "two"
        with pytest.raises(ValueError, match="budget"):
            check_budget(db, reference, plan, agent="a", retry_of="two")
        with pytest.raises(ValueError, match="budget"):
            reserve(db, reference, plan, agent="a", run_id="three", retry_of="two")
        with pytest.raises(ValueError, match="budget"):
            reserve(db, reference, {**plan, "request_id": "new"}, agent="a", run_id="new")
    with database(write=False) as db:
        board = standings(db, "units", 1)
        assert [r["attempt"] for r in board.entries] == [1, 2]
        assert board.entries[1]["retry_of"] == "one"
        assert board.agents[0]["rank"] is None
        assert board.agents[0]["attempts"] == 2
        assert board.agents[0]["cost"] == 6


def test_max_duration_opt_out_and_version_isolation(database, config, plan, result):
    config["budget"] = {"runs_per_agent": 1, "seconds_per_run": 5}
    with database() as db:
        for version, seconds in [(1, 5.01), (2, 5)]:
            reference = freeze({**config, "version": version}, plan)
            for enabled in (False, True):
                run_id = f"{version}-{enabled}"
                current = {**plan, "request_id": run_id, "log_to_leaderboard": enabled}
                reserve(db, reference, current, agent="a", run_id=run_id)
                verified = persist(
                    db,
                    reference,
                    current,
                    run_id,
                    result,
                    seconds=seconds,
                    scoring_fingerprints=[reference.scoring],
                )
                assert bool(verified.headline.comparability_key) == (version == 2 and enabled)
            board = standings(db, "units", version)
            assert board.agents[0]["attempts"] == 1
            assert {row["reason"] for row in board.entries} == {
                "opted_out",
                "over_budget" if version == 1 else None,
            }
        with pytest.raises(KeyError):
            standings(db, "units", 3)


def test_pinned_reference_and_plan_conflicts(database, reference, plan, config, result):
    with database() as db:
        reserve(db, reference, plan, agent="a", run_id="first")
        with pytest.raises(ValueError, match="competitor"):
            reserve(db, reference, plan, agent="b", run_id="second")
        with pytest.raises(ValueError, match="Run ID"):
            reserve(db, reference, {**plan, "request_id": "other"}, agent="b", run_id="first")
        with pytest.raises(ValueError, match="body"):
            reserve(db, reference, {**plan, "task": "evaluate"}, agent="a", run_id="second")
        with pytest.raises(ValueError, match="membership"):
            reserve(db, reference, {**plan, "leaderboard": None}, agent="a", run_id="second")
        for changed in (
            freeze(config, {**plan, "snapshot": "new"}),
            freeze({**config, "budget": {"runs_per_agent": 90}}, plan),
        ):
            with pytest.raises(ValueError, match="Frozen"):
                reserve(db, changed, plan, agent="a", run_id="second")
        with pytest.raises(ValueError, match="plan differ"):
            persist(db, reference, {**plan, "request_id": "other"}, "first", result)
        with pytest.raises(ValueError, match="Unreserved"):
            persist(db, reference, plan, "other", result)
        for value in (-1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite"):
                persist(db, reference, plan, "first", result, seconds=value)


def test_rollbacks_and_write_once_publication(database, reference, plan, result):
    with pytest.raises(OSError), database() as db:
        reserve(db, reference, plan, agent="a", run_id="rollback")
        raise OSError("shared store failed during reservation")
    with database() as db:
        assert reserve(db, reference, plan, agent="a", run_id="ok") == ("ok", True)
    evidence = [reference.scoring]
    with pytest.raises(OSError), database() as db:
        persist(db, reference, plan, "ok", result, scoring_fingerprints=evidence)
        raise OSError("shared store failed during persistence")
    with database() as db:
        assert standings(db, "units", 1).entries[0]["reason"] == "running"
        saved = persist(db, reference, plan, "ok", result, scoring_fingerprints=evidence)
    with database() as db:
        assert persist(db, reference, plan, "ok", saved, scoring_fingerprints=evidence) == saved
        with pytest.raises(ValueError, match="finalized"):
            fail(db, "ok")
        with pytest.raises(ValueError, match="finalized"):
            persist(db, reference, plan, "ok", result, scoring_fingerprints=evidence, cost=1)
        assert len(standings(db, "units", 1).entries) == 1


def test_claimed_key_without_score_evidence_and_ineligible_outputs(
    database, reference, plan, result
):
    def claimed(key):
        return replace(result, headline=replace(result.headline, comparability_key=key))

    cases = [
        ("unverified", claimed(reference.comparability_key), [], {}),
        ("disputed", claimed("units-v1"), [reference.scoring], {}),
        ("incomplete", replace(result, metrics={}), [reference.scoring], {}),
        (
            "incomplete",
            replace(result, metrics={"test/units_mae": float("nan")}),
            [reference.scoring],
            {},
        ),
        (
            "diagnostic",
            result,
            [reference.scoring],
            {"source_run_id": "baseline", "task": "evaluate"},
        ),
    ]
    with database() as db:
        for i, (_reason, candidate, fingerprints, change) in enumerate(cases):
            current = {**plan, **change, "request_id": str(i)}
            reserve(db, reference, current, agent="a", run_id=str(i))
            saved = persist(
                db, reference, current, str(i), candidate, scoring_fingerprints=fingerprints
            )
            assert saved.headline.comparability_key is None
        board = standings(db, "units", 1)
        assert board.baseline_run_id is None
        assert [row["reason"] for row in board.entries] == [case[0] for case in cases]
        assert all(row["rank"] is None for row in board.entries)


def test_resume_from_pinned_definition_and_measure_duration(database, reference, plan, result):
    with database() as db:
        version = db.execute("SELECT version FROM store_info").fetchone()
        reserve(db, reference, plan, agent="a", run_id="resumed")
        db.execute("UPDATE ranking_attempts SET started_at=started_at - INTERVAL '1 hour'")
    with database() as db:
        recovered = load_reference(db, "units", 1)
        assert recovered == reference
        assert db.execute("SELECT version FROM store_info").fetchone() == version
        persist(db, recovered, plan, "resumed", result, scoring_fingerprints=[reference.scoring])
        entry = standings(db, "units", 1).entries[0]
        assert not entry["eligible"] and entry["reason"] == "over_budget"
        assert entry["seconds"] >= 3600
        db.execute("UPDATE ranking_boards SET comparability_key='units-v1'")
        with pytest.raises(ValueError, match="comparison key"):
            load_reference(db, "units", 1)


def test_exact_agent_ties_and_stable_representatives(database, reference, plan, result):
    with database() as db:
        for key, agent in (("z", "one"), ("b", "two"), ("a", "one")):
            candidate = {**plan, "request_id": key}
            reserve(db, reference, candidate, agent=agent, run_id=key)
            persist(db, reference, candidate, key, result, scoring_fingerprints=[reference.scoring])
        board = standings(db, "units", 1)
        assert board.baseline_run_id == "z"
        assert [(r["run_id"], r["rank"]) for r in board.agents] == [("a", 1), ("b", 1)]

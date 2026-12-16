import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pandas as pd
import pytest

from machine_learning_lib.tracking import (
    compare_runs,
    db_status,
    findings,
    fold_summary,
    list_runs,
    lookup_run,
    publish,
    record_finding,
)


def test_bounded_id_lookup_and_latest(store, persist, tracker, monkeypatch):
    assert db_status(store)["schema_version"] is None
    assert list_runs(store) == []
    assert not store.path.exists()
    persist("baseline")
    plan = {"experiment_label": "depth-8"}
    persist("cv", plan=plan)
    persist("cv", plan=plan, run_id="second")
    with store._connection(write=True) as db:
        db.execute(
            "UPDATE runs SET finished_at='2026-02-01' WHERE task='cross_validation'"
        )
    monkeypatch.setattr(store, "read_archive", lambda *_: pytest.fail("model loaded"))
    monkeypatch.setattr(store, "read_table", lambda *_: pytest.fail("table loaded"))
    rows = list_runs(
        store,
        template="example.baseline",
        task="cross_validation",
        status="completed",
        experiment_label="depth-8",
        limit=1,
    )
    assert [r["run_id"] for r in rows] == ["second"]
    assert list_runs(store, template="' OR true --") == []
    assert [r["run_id"] for r in list_runs(store, run_id="baseline")] == ["baseline"]
    with pytest.raises(ValueError, match="limit"):
        list_runs(store, limit=0)
    with pytest.raises(KeyError):
        lookup_run(store, "missing")
    assert db_status(store)["schema_version"] == 3
    publish(store, tracker, "cv")
    row = lookup_run(store, "cv")
    assert row["report_pending"] and row["tracking"]["status"] == "confirmed"
    assert row["sync"] is None and row["seed"] == 42
    json.dumps([rows, row, db_status(store)], allow_nan=False)


def test_pinned_comparison_no_rank_or_imputation(store, persist):
    for key in ["baseline", "cv", "retry", "diagnostic", "partial", "private", "other"]:
        persist(key)
    comparison = compare_runs(store, "baseline", "retry")
    assert comparison["delta"] == 1.15 - 1.14 and comparison["split"] == "test"
    assert comparison["candidate"]["selected_point"] == "trial_7"
    assert comparison["baseline"]["agent"] == "a"
    assert compare_runs(store, "cv", "retry")["delta"] == 0
    assert "rank" not in comparison["candidate"]
    for key, reason in [
        ("other", "comparability_key"),
        ("private", "unverified"),
        ("partial", "missing_headline"),
        ("diagnostic", "missing_headline"),
    ]:
        output = compare_runs(store, "cv", key)
        assert output["delta"] is None and reason in output["mismatches"]
    persist("baseline", run_id="no-score", metrics={})
    assert compare_runs(store, "baseline", "no-score")["delta"] is None
    persist("cv", run_id="changed", plan={"fingerprints": {"scoring": "new"}})
    assert compare_runs(store, "cv", "changed")["mismatches"] == ["scoring_fingerprint"]
    json.dumps(comparison, allow_nan=False)


@pytest.mark.parametrize("key,worst", [("cv", 1), ("other", 0), ("retry", 3)])
def test_selected_fold_evidence(examples, store, persist, key, worst):
    row = next(r for r in examples["runs"] if r["run_id"] == key)
    point = row["selected_point"]
    scores = examples["evidence"][key]["test"]
    metric = row["headline"]["metric"]
    frame = pd.DataFrame(
        {
            "point_id": [point] * len(scores) + ["unselected"],
            "fold": [*range(len(scores)), 0],
            f"test/{metric}": [*scores, None],
        }
    )
    persist(key, tables={"folds": frame})
    details = fold_summary(store, key)
    assert details["worst_fold"] == worst
    assert details["test_scores"] == scores
    assert details["test_std"] == row["headline"]["std"]
    assert details["validation_mean"] == row["metrics"][f"validation/{metric}"]
    persist(key, run_id="incomplete", tables={"folds": frame.iloc[1:]})
    with pytest.raises(ValueError, match="Incomplete"):
        fold_summary(store, "incomplete")


def test_finding_provenance_corrections_and_competing_clients(store, persist):
    persist("baseline")
    persist("cv", tables={"folds": pd.DataFrame({"fold": [0, 1]})})
    persist("other")
    claim = {
        "finding_id": "review-1",
        "agent": {"client": "codex", "model": "example"},
        "hypothesis": "A wider window might help",
        "baseline_run_id": "baseline",
        "evidence": {
            "metric": "test/units_mae",
            "candidate": -999,
            "delta": 10,
            "tables": ["folds"],
            "unsupported": 7,
        },
        "conclusion": "Recheck sample size",
    }
    with ThreadPoolExecutor(max_workers=3) as pool:
        reports = list(pool.map(lambda _: record_finding(store, "cv", claim), range(3)))
    assert reports[0] == reports[1] == reports[2]
    assert reports[0]["evidence"] == {
        "metric": "test/units_mae",
        "candidate": 1.15,
        "baseline": 1.14,
        "delta": 1.15 - 1.14,
        "tables": ["folds"],
    }
    assert not lookup_run(store, "cv")["report_pending"]
    with pytest.raises(ValueError, match="conflict"):
        record_finding(store, "cv", {**claim, "agent": "different"})
    with pytest.raises(ValueError, match="comparable"):
        record_finding(store, "cv", {**claim, "baseline_run_id": "other"})
    with pytest.raises(ValueError, match="Unknown evidence table"):
        record_finding(store, "cv", {**claim, "evidence": {"tables": ["trials"]}})
    correction = {
        **claim,
        "finding_id": "review-2",
        "supersedes": "review-1",
        "conclusion": "More data needed",
    }
    record_finding(store, "cv", correction)
    history = findings(store, "cv")
    assert [r["superseded"] for r in history] == [True, False]
    assert history[0]["conclusion"] == claim["conclusion"]
    assert history[1]["agent"] == claim["agent"]


def test_failed_lookup_preserves_details(store, example_request, persist):
    persist("baseline")
    failed, _ = store.reserve(replace(example_request, request_id="failed"), {})
    store.fail(failed, "missing objective")
    result = compare_runs(store, "baseline", failed)
    assert result["delta"] is None
    assert result["candidate"]["failure"] == "missing objective"
    assert list_runs(store, status="failed")[0]["run_id"] == failed


def test_documented_json_hooks(store, persist):
    from pathlib import Path

    docs = Path(__file__).with_name("README.md").read_text()
    claim, expected, excerpt = [
        json.loads(block.partition("```")[0]) for block in docs.split("```json")[1:]
    ]
    persist("baseline")
    persist("cv")
    persist("diagnostic")
    assert record_finding(store, "cv", claim) == expected
    comparison = compare_runs(store, "baseline", "diagnostic")
    for key, value in excerpt.items():
        if isinstance(value, dict):
            assert {k: comparison[key][k] for k in value} == value
        else:
            assert comparison[key] == value

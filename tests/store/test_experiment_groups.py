"""An experiment owns every attempt, even without the CLI or a leaderboard."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from shutil import copytree

import duckdb
import pytest

import machine_learning_lib as ml
from machine_learning_lib.api.locations import result_store
from machine_learning_lib.tracking import list_runs, never_sent


@pytest.fixture
def project(example_project):
    return ml.project(example_project)


def test_single_run_retry_and_unrelated_request(project, example_request, example_result):
    store = result_store(project)
    key, _ = store.reserve(example_request, {})
    store.fail(key, "interrupted")
    failed = store.get_run(key)
    assert failed.experiment_id
    retry, _ = store.reserve(example_request, {}, retry_failed=True)
    saved = store.persist(retry, example_request, example_result, plan={})
    assert saved.experiment_id == failed.experiment_id
    other = store.persist(
        "other", replace(example_request, request_id="independent"), example_result
    )
    assert other.experiment_id != saved.experiment_id
    assert len(ml.list_experiments(project=project)) == 2
    group = ml.get_experiment(saved.experiment_id, project=project)
    assert group["hypothesis"] and group["run_count"] == 2
    assert group["test_attempts"] == group["attempts"] == 2
    by_id = {row["run_id"]: row for row in group["runs"]}
    assert by_id[key]["failure"] == "interrupted"
    assert by_id[retry]["metrics"] == saved.metrics
    assert group["failed_runs"] == group["completed_runs"] == 1
    assert {r["run_id"] for r in group["runs"]} == {key, retry}
    with store._connection(write=True) as db, pytest.raises(duckdb.ConstraintException):
        db.execute("UPDATE runs SET experiment_id = 'missing' WHERE run_id='other'")


def test_lifecycle_and_membership(project, example_request, example_result):
    store = result_store(project)
    plan = {"experiment_id": "depth", "hypothesis": "Does depth help?"}
    baseline = store.persist("baseline", replace(example_request, request_id="b"), example_result)
    trial, _ = store.reserve(example_request, plan)
    with pytest.raises(ValueError, match="running"):
        ml.finish_experiment("depth", conclusion="premature", project=project)
    store.persist(trial, example_request, example_result, plan=plan)
    with pytest.raises(ValueError, match="best"):
        ml.finish_experiment(
            "depth", best_run_id=baseline.run_id, conclusion="bad", project=project
        )
    finished = ml.finish_experiment(
        "depth",
        best_run_id=trial,
        conclusion="Lower error",
        next_experiment="Try width",
        project=project,
    )
    assert finished["status"] == "completed" and finished["best_run_id"] == trial
    assert finished["next_experiment"] == "Try width"
    assert store.reserve(example_request, plan) == (trial, False)
    with pytest.raises(ValueError, match="closed"):
        store.reserve(replace(example_request, request_id="extra"), plan)
    assert len(list_runs(store, experiment_id="depth")) == 1
    assert len(ml.list_experiments(project=project, status="completed")) == 1


@pytest.mark.parametrize("limit", ["max_runs", "max_test_runs"])
def test_experiment_limits_are_atomic(project, example_request, limit):
    store = result_store(project)
    plan = {"experiment_id": "compare", limit: 1, "options": {"score_on": "test"}}

    def reserve(key):
        try:
            return store.reserve(replace(example_request, request_id=key), plan)[0]
        except ValueError as exc:
            assert "budget" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        ids = list(pool.map(reserve, ["a", "b"]))
    assert ids.count(None) == 1
    assert len(list_runs(store)) == 1
    key = next(key for key in ids if key)
    store.fail(key, "fit failed")
    request = replace(example_request, request_id=store.get_run(key).request_id)
    with pytest.raises(ValueError, match="budget"):
        store.reserve(request, plan, retry_failed=True)
    if limit == "max_test_runs":
        validation = replace(example_request.options, score_on="validation")
        store.reserve(
            replace(example_request, options=validation), {**plan, "options": asdict(validation)}
        )


def test_invalid_or_conflicting_experiments_leave_no_attempts(project, example_request):
    store = result_store(project)
    for options in ({"experiment_id": " "}, {"max_runs": 0}, {"baseline_run_id": "unknown"}):
        with pytest.raises(ValueError):
            store.reserve(example_request, options)
    assert not ml.list_experiments(project=project)
    plan = {"experiment_id": "depth", "hypothesis": "Increase depth", "max_seconds": 30}
    store.reserve(example_request, plan)
    another = replace(example_request, request_id="another")
    with pytest.raises(ValueError, match="hypothesis"):
        store.reserve(another, {**plan, "hypothesis": "Something else"})
    with store._connection(write=True) as db:
        db.execute("UPDATE experiments SET created_at=current_timestamp - INTERVAL 1 HOUR")
    with pytest.raises(ValueError, match="budget"):
        store.reserve(another, plan)
    assert len(list_runs(store)) == 1


def test_sync_keeps_unranked_retry_spend(project, tmp_path, example_request, example_result):
    other = ml.project(copytree(project.root, tmp_path / "other"))
    store = result_store(project)
    plan = {**asdict(example_request), "experiment_id": "small", "max_runs": 2}
    failed, _ = store.reserve(example_request, plan)
    store.fail(failed, "interrupted")
    retry, _ = store.reserve(example_request, plan, retry_failed=True)
    store.persist(retry, example_request, example_result, plan=plan)
    (imported,) = ml.sync(project=other, from_project=project, run_id=retry)
    assert imported["status"] == "imported"
    assert imported["experiment_id"] == "small"
    group = ml.get_experiment("small", project=other)
    assert group["run_count"] == 1
    assert group["attempts"] == 2 and group["runs"][0]["retry_of"] == failed
    with pytest.raises(ValueError, match="budget"):
        result_store(other).reserve(
            replace(example_request, request_id="extra"), {"experiment_id": "small"}
        )


def test_summary_does_not_mix_two_agents_or_questions(project, example_request, example_result):
    store = result_store(project)
    for key, agent in (("a", "alice"), ("b", "bob")):
        plan = {"experiment_id": "demo", "agent": agent, "hypothesis": "Test depth"}
        store.persist(key, replace(example_request, request_id=key), example_result, plan=plan)
    group = ml.get_experiment("demo", project=project)
    assert group["agent"] == "alice"
    assert {r["agent"] for r in group["runs"]} == {"alice", "bob"}
    with pytest.raises(ValueError):
        ml.get_experiment(None, project=project)


def test_unlabelled_validation_and_project_history(project, example_request, example_result):
    request = replace(
        example_request, options=replace(example_request.options, score_on="validation")
    )
    store = result_store(project)
    result = store.persist("val", request, example_result, plan={"experiment_id": "depth"})
    assert project.get_experiment(result.experiment_id)["test_attempts"] == 0
    options = {"status": "abandoned", "conclusion": "Change the evaluation window."}
    closed = project.finish_experiment("depth", **options)
    assert closed == project.finish_experiment("depth", **options)
    assert project.list_experiments(status="abandoned")[0]["experiment_id"] == "depth"


def test_old_labels_are_searchable_but_do_not_merge_requests(project):
    from machine_learning_lib.results._database import _MIGRATIONS

    store = result_store(project)
    store.path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(store.path)) as db:
        db.execute(_MIGRATIONS[0])
        db.execute(_MIGRATIONS[1])
        db.execute("INSERT INTO store_info VALUES ('example', 2)")
        db.execute("""
            INSERT INTO runs (run_id,request_id,request_hash,project_name,template,task,
                              profile,backend,status,plan,attempt,retry_of)
            SELECT k, req, 'hash', 'example', 'baseline', 'train', 'local', 'local',
                   'failed', '{"experiment_label":"trees","hypothesis":"Will depth help?"}', n, p
            FROM (VALUES ('old','q',1,NULL), ('retry','q',2,'old'), ('another','b',1,NULL))
                 t(k,req,n,p)
        """)
    before = list_runs(store, experiment_label="trees")
    groups = {r["run_id"]: r["experiment_id"] for r in before}
    assert groups["old"] == groups["retry"] != groups["another"]
    assert ml.get_experiment(groups["old"], project=project)["attempts"] == 2
    assert ml.db_status(project=project)["schema_version"] == 2
    assert never_sent(store)["runs"] == ["another", "old", "retry"]
    ml.finish_experiment(
        groups["old"], project=project, status="abandoned", conclusion="Input error"
    )
    assert ml.db_status(project=project)["schema_version"] == 3
    assert list_runs(store, experiment_label="trees") == before
    group = ml.get_experiment(groups["old"], project=project)
    assert group["name"] == "trees" and group["hypothesis"] == "Will depth help?"


def test_concurrent_previews_can_share_one_question(project, example_request):
    from machine_learning_lib.results._experiments import bind

    store = result_store(project)
    plans = []
    for agent in ("a", "b"):
        request = replace(example_request, request_id=agent)
        plan = {"agent": agent, "hypothesis": "Does depth help?"}
        bind(store, request, plan, {"experiment_id": "depth"})
        plans.append((request, plan))
    assert not store.path.exists()
    for request, plan in plans:
        store.reserve(request, plan)
    group = project.get_experiment("depth")
    assert group["agent"] == "a" and group["running_runs"] == 2
    assert {row["agent"] for row in group["runs"]} == {"a", "b"}
    for request, original in plans:
        replay = {"agent": request.request_id, "hypothesis": "Does depth help?"}
        bind(store, request, replay, {"experiment_id": "depth"})
        assert replay == original

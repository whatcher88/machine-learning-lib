import json
import os
import sys
from contextlib import contextmanager
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace

import pandas as pd
import pytest
from boards import segments_table

from machine_learning_lib.tracking import WandbTracker, publish, reconcile, start
from machine_learning_lib.tracking.records import segments_id, segments_record
from machine_learning_lib.types import TaskResult


def _stored(value):
    """W&B drops empty mappings from a run's config."""
    if not isinstance(value, dict):
        return value
    return {k: _stored(v) for k, v in value.items() if v != {}}


class FakeConfig(dict):
    """W&B refuses to change a value unless the caller allows it."""

    def update(self, values, allow_val_change=False):
        for key, value in values.items():
            if key in self and self[key] != value and not allow_val_change:
                raise ValueError(f"Attempted to change {key}")
            self[key] = value


class FakeClient:
    default_entity = "team"
    path = "team/example"

    def __init__(self):
        self.runs_by_id = {}
        self.starts = []
        self.artifacts = []

    def Api(self):
        return self

    def runs(self, path, *, filters):
        assert path == self.path
        key = filters["name"]
        return [self.runs_by_id[key]] if key in self.runs_by_id else []

    def init(self, **kwargs):
        self.starts.append(kwargs)
        if (job := os.environ.get("TRAINING_JOB_NAME")) and not kwargs["settings"].get(
            "sagemaker_disable"
        ):
            # Inside a SageMaker job, the real client replaces even an explicit ID.
            kwargs = {**kwargs, "id": f"{job}-x1y2z3-algo-1"}
        key = kwargs["id"]
        assert kwargs["resume"] == ("must" if key in self.runs_by_id else "never")
        previous = self.runs_by_id.get(key)
        kwargs["config"] = FakeConfig(
            {**(previous.config if previous else {}), **_stored(kwargs["config"])}
        )
        run = SimpleNamespace(**kwargs, summary={}, state="running", logs=[], axes=[])
        run.log = run.logs.append
        run.define_metric = lambda name, step_metric=None: run.axes.append((name, step_metric))

        def finish(exit_code):
            run.state = "failed" if exit_code else "finished"

        run.finish = finish
        run.log_artifact = lambda artifact: artifact
        self.runs_by_id[key] = run
        return run

    def Table(self, *, dataframe, allow_mixed_types):
        assert allow_mixed_types
        return dataframe

    plot = SimpleNamespace(bar=lambda table, label, value, title: ("bar", table, label, value))

    def Artifact(self, name, *, type):
        assert type == "finding"

        @contextmanager
        def new_file(path, encoding):
            assert path == "finding.json" and encoding == "utf-8"
            with StringIO() as stream:
                yield stream
                self.artifacts.append(json.loads(stream.getvalue()))

        return SimpleNamespace(
            new_file=new_file,
            wait=lambda: SimpleNamespace(qualified_name=f"{self.path}/{name}:v0"),
        )


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    return WandbTracker(client=FakeClient())


def test_optional_sdk_loaded_only_for_provider_calls(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    tracker = WandbTracker()
    with pytest.raises(ImportError, match="Install wandb"):
        tracker.lookup("example", "cv")


@pytest.mark.parametrize(
    "key", ["baseline", "cv", "retry", "diagnostic", "partial", "private", "other"]
)
def test_task_columns_and_full_precision(key, store, persist, provider, examples):
    row = next(r for r in examples["runs"] if r["run_id"] == key)
    plan = {
        "snapshot": "orders",
        "actor": "worker",
        "git_revision": "abcdef",
        "package_versions": {"example": "1"},
        "partitions": {"test": ["row-1"]},
        "scored_keys": ["row-2"],
        "hypothesis": "candidate",
        "pipeline": {"nested": [{"token": "private-value"}]},
        "parent_run_id": "parent",
    }
    persist(key, plan=plan, diagnostics={"cost": 1.2, "resource_usage": {"cpu": 2}})
    assert publish(store, provider, key)["status"] == "confirmed"
    sdk = provider.client
    run = sdk.runs_by_id[key]
    assert run.project == "example" and run.group == "example.baseline"
    assert run.name == f"example.baseline-{row['task']}" and run.job_type == row["task"]
    assert run.tags == ["orders", "units"]
    text = json.dumps(run.config)
    assert not any(value in text for value in ("private-value", "row-1", "row-2"))
    # The recipe, machine settings and file addresses stay in the local database.
    assert not {"config", "resources", "package_versions", "artifacts"} & set(provider.lookup("example", key))
    assert run.settings["disable_git"] and run.settings["x_disable_machine_info"]
    assert not run.settings["x_save_requirements"]
    remote = provider.lookup("example", key)
    for field in (
        "actor",
        "git_revision",
        "parent_run_id",
        "hypothesis",
    ):
        assert remote[field] == plan[field]
    assert remote["seed"] == 42 and remote["resource_usage"] == {"cpu": 2}
    assert run.summary["cost"] == 1.2
    assert run.summary["hypothesis"] == "candidate" and run.summary["backend"] == "local"
    assert run.summary["log_to_leaderboard"] is row["log_to_leaderboard"]
    for metric, value in row["metrics"].items():
        assert run.summary[metric] == value
    headline = {
        k.removeprefix("headline/"): v
        for k, v in run.summary.items()
        if k.startswith("headline/")
    }
    assert headline == (row["headline"] or {})
    assert publish(store, provider, key)["status"] == "confirmed"
    assert len(sdk.starts) == 1


def test_interrupted_writer_and_disputed_summary(store, persist, provider, monkeypatch):
    persist("cv")
    client = provider.client
    init = client.init

    class BrokenSummary(dict):
        def update(self, values):
            raise TimeoutError

    def interrupt(**kwargs):
        run = init(**kwargs)
        run.summary = BrokenSummary()
        return run

    with monkeypatch.context() as patch:
        patch.setattr(client, "init", interrupt)
        assert publish(store, provider, "cv")["status"] == "pending"
    assert client.runs_by_id["cv"].state == "failed"
    assert publish(store, provider, "cv")["status"] == "confirmed"
    assert [start["resume"] for start in client.starts] == ["never", "must"]
    client.runs_by_id["cv"].summary["headline/value"] = 0
    assert reconcile(store, provider, "cv")["status"] == "disputed"
    assert publish(store, provider, "cv")["status"] == "disputed"
    assert len(client.starts) == 2


def test_failed_run_and_versioned_report(store, provider, example_request):
    key, _ = store.reserve(replace(example_request, task="tune"), {})
    store.fail(key, "failed attempt")
    assert publish(store, provider, key)["status"] == "confirmed"
    assert "failed attempt" not in json.dumps(provider.client.runs_by_id[key].config)
    assert provider.client.runs_by_id[key].state == "failed"
    report = store.record_finding(
        key, {"finding_id": "review", "author": "me", "conclusion": "retry"}
    )
    receipt = publish(store, provider, key, finding_id="review")
    assert receipt["status"] == "confirmed"
    linked = provider.client.runs_by_id[receipt["run_id"]]
    assert linked.summary["finding/artifact"].endswith(":v0")
    assert linked.summary["finding/summary"] == "retry"
    assert (
        not linked.summary["log_to_leaderboard"]
        and linked.summary["source_run_id"] == key
    )
    assert publish(store, provider, key, finding_id="review")["status"] == "confirmed"
    assert provider.client.artifacts == [report]


def test_run_listed_before_its_summary_is_pending(store, persist, provider):
    persist("cv")
    publish(store, provider, "cv")
    run = provider.client.runs_by_id["cv"]
    summary, run.summary = run.summary, {"_runtime": 1}
    assert reconcile(store, provider, "cv")["status"] == "pending"
    run.summary = summary
    assert reconcile(store, provider, "cv")["status"] == "confirmed"


def test_projects_share_one_provider_project(store, persist, provider):
    provider.project, provider.client.path = "shop", "team/shop"
    persist("baseline")
    store.record_finding("baseline", {"finding_id": "review", "author": "me", "conclusion": "keep"})
    receipts = [publish(store, provider, "baseline", finding_id=f) for f in (None, "review")]
    assert [r["status"] for r in receipts] == ["confirmed", "confirmed"]
    runs = provider.client.runs_by_id
    assert {run.project for run in runs.values()} == {"shop"}
    # A finding carries its board, so a table can show the findings of one leaderboard.
    linked = runs[receipts[1]["run_id"]]
    assert linked.summary["leaderboard"] == "units" and linked.tags == ["units"]
    assert json.loads(linked.config["record"])["project_name"] == "example"


def test_a_report_by_segment_is_its_own_w_and_b_run(store, persist, provider):
    persist("baseline")
    table = segments_table()
    definition = table["definition_digest"].iloc[0]
    store.save_segment_scores("baseline", table)
    assert publish(store, provider, "baseline", definition=definition)["status"] == "confirmed"
    client = provider.client
    remote = client.runs_by_id[segments_id(store, "baseline", definition)]
    assert (remote.job_type, remote.group, remote.state) == ("segments", "example.baseline", "finished")
    # A library from before the reports reads only "record", so it leaves this run out.
    assert "record" not in remote.config and "started" not in remote.config
    assert json.loads(remote.config["segments"]) == segments_record(store, "baseline", definition)
    assert client.artifacts == [] and not any(key.startswith("results/") for key in remote.summary)
    assert remote.logs == []
    assert remote.summary["source_run_id"] == "baseline" and remote.summary["leaderboard"] == "units"
    # A score that was changed in W&B is a dispute.
    changed = json.loads(remote.config["segments"])
    changed["scores"]["all"]["metrics"]["rmse"] = 0.0
    remote.config["segments"] = json.dumps(changed)
    assert reconcile(store, provider, "baseline", definition=definition)["status"] == "disputed"


def test_injected_headline_on_diagnostic_is_disputed(store, persist, provider):
    persist("diagnostic")
    publish(store, provider, "diagnostic")
    provider.client.runs_by_id["diagnostic"].summary["headline/value"] = 0.99
    assert reconcile(store, provider, "diagnostic")["status"] == "disputed"


def test_wrong_review_artifact_is_disputed(store, persist, provider):
    persist("baseline")
    store.record_finding("baseline", {"finding_id": "first", "author": "a"})
    receipt = publish(store, provider, "baseline", finding_id="first")
    linked = provider.client.runs_by_id[receipt["run_id"]]
    linked.summary["finding/artifact"] = "team/example/unrelated:v1"
    assert (
        reconcile(store, provider, "baseline", finding_id="first")["status"]
        == "disputed"
    )


def test_configured_provider_and_local_board_share_decisions(
    example_project, tmp_path, monkeypatch, provider
):
    import os

    import machine_learning_lib as ml

    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    monkeypatch.setitem(sys.modules, "wandb", provider.client)
    marker = example_project / "mlproject.yaml"
    with marker.open("a") as stream:
        stream.write("\ntracking: {provider: wandb, entity: team, required: true}\n")
    recipe = (example_project / "templates/example.search.yaml").read_text()
    (example_project / "templates/variant.yaml").write_text(
        recipe.replace("model_name: example.search", "model_name: variant") + "\ntrainer: {seed: 73}\n"
    )
    project = ml.project(example_project)
    base = project.run("example.search", agent="one")
    cv = project.run("example.search", task="cross_validation", agent="one")
    winner = project.run("variant", task="validation_curves", agent="two")
    diagnostic = project.run("variant", task="adversarial_validation", agent="two")
    local = ml.leaderboard("units", project=project)
    remote = ml.leaderboard("units", project=project, source="wandb")
    assert local["entries"] == remote["entries"]
    ml.report(cv.run_id, {"finding_id": "note", "author": "one", "conclusion": "stable"}, project=project)
    ranked = ml.leaderboard("units", project=project)["entries"]
    assert {r["run_id"]: r["findings"] for r in ranked if r["findings"]} == {cv.run_id: ["stable"]}
    assert len(provider.client.starts) - 1 == len(remote["entries"]) == 4
    entries = {r["run_id"]: r for r in remote["entries"]}
    assert local["baseline_run_id"] == base.run_id
    assert entries[diagnostic.run_id]["rank"] is None
    assert entries[diagnostic.run_id]["headline"] is None
    assert provider.client.runs_by_id[winner.run_id].config["record"].count('"seed":73') == 1
    for result in (base, cv, winner):
        entry = entries[result.run_id]
        assert entry["eligible"] and entry["rank"] is not None
        assert entry["tracking_status"] == "confirmed"
        summary = provider.client.runs_by_id[result.run_id].summary
        assert summary["selected_point"] == entry["selected_point"] == result.selected_point
        for key, value in entry["headline"].items():
            assert summary[f"headline/{key}"] == value == getattr(result.headline, key)
    provider.client.runs_by_id[winner.run_id].summary["headline/value"] = 999
    checked = ml.leaderboard("units", project=project, source="wandb")
    assert checked["entries"] == ml.leaderboard("units", project=project)["entries"]
    assert (
        next(e for e in checked["entries"] if e["run_id"] == winner.run_id)["reason"]
        == "tracking_disputed"
    )


def test_run_opens_at_the_start_and_completes_in_place(store, provider, example_request):
    plan = {"agent": "me", "leaderboard": {"name": "units", "version": 1}}
    key, _ = store.reserve(example_request, plan)
    assert start(store, provider, key) is None
    run = provider.client.runs_by_id[key]
    assert run.state == "running" and run.group == "example.baseline" and run.job_type == "train"
    assert run.summary["status"] == "running" and run.summary["agent"] == "me"
    assert "record_sha256" not in run.summary
    store.persist(key, example_request, TaskResult({"test/units_mae": 0.5}), plan=plan)
    assert publish(store, provider, key)["status"] == "confirmed"
    assert run.state == "finished" and run.summary["status"] == "completed"
    assert run.summary["test/units_mae"] == 0.5
    assert len(provider.client.starts) == 1


def test_failed_run_completes_the_open_run(store, provider, example_request):
    key, _ = store.reserve(example_request, {})
    start(store, provider, key)
    store.fail(key, "private error")
    assert publish(store, provider, key)["status"] == "confirmed"
    run = provider.client.runs_by_id[key]
    assert run.state == "failed" and run.summary["status"] == "failed"
    assert len(provider.client.starts) == 1


def test_another_process_completes_an_abandoned_run(store, provider, example_request):
    key, _ = store.reserve(example_request, {})
    start(store, provider, key)
    store.fail(key, "killed")
    later = WandbTracker(client=provider.client)
    # W&B needs some minutes to notice that the first process stopped.
    assert publish(store, later, key)["status"] == "pending"
    provider.client.runs_by_id[key].state = "crashed"
    assert publish(store, later, key)["status"] == "confirmed"
    assert [s["resume"] for s in provider.client.starts] == ["never", "must"]


def test_finished_run_listed_before_its_record_is_pending(store, provider, example_request):
    key, _ = store.reserve(example_request, {})
    start(store, provider, key)
    store.persist(key, example_request, TaskResult({"test/units_mae": 0.5}), plan={})
    publish(store, provider, key)
    config = provider.client.runs_by_id[key].config
    record = config.pop("record")
    assert reconcile(store, provider, key)["status"] == "pending"
    config["record"] = record
    assert reconcile(store, provider, key)["status"] == "confirmed"


def test_unavailable_provider_never_blocks_the_start(store, provider, example_request, monkeypatch):
    def offline(**kwargs):
        raise ConnectionError("private details")

    key, _ = store.reserve(example_request, {})
    monkeypatch.setattr(provider.client, "init", offline)
    assert start(store, provider, key) == "ConnectionError"


def test_finished_run_still_showing_its_first_summary_is_pending(store, provider, example_request):
    key, _ = store.reserve(example_request, {})
    start(store, provider, key)
    run = provider.client.runs_by_id[key]
    first = dict(run.summary)
    store.persist(key, example_request, TaskResult({"test/units_mae": 0.5}), plan={})
    publish(store, provider, key)
    final, run.summary = run.summary, first
    assert reconcile(store, provider, key)["status"] == "pending"
    run.summary = final
    assert reconcile(store, provider, key)["status"] == "confirmed"


PLAN = {
    "problem": "regression",
    "dataset": {"features": ["visits", "price"], "uri": "s3://private-bucket/rows.parquet"},
    "pipeline": {"estimator": {"name": "catboost", "parameters": {"depth": 4, "options": {}}}},
    "trainer": {"seed": 42, "token": "private-value"},
    "evaluation": [{"name": "units_mae", "parameters": {}}],
    "options": {"parameters": {"folds": 2}},
}


def _tables():
    history = [
        {"point_id": "train", "fold": 0, "split": split, "metric": "MAE", "step": i, "value": v}
        for split, values in (("train", (3.0, 2.0)), ("validation", (4.0, 3.5)))
        for i, v in enumerate(values, 1)
    ]
    importance = [
        {"feature": "price", "value": 70.0, "rank": 1, "point_id": "train", "fold": 0},
        {"feature": "visits", "value": 30.0, "rank": 2, "point_id": "train", "fold": 0},
    ]
    folds = [{"point_id": "train", "fold": i, "test/units_mae": 0.5 + i} for i in range(2)]
    return {
        "training_history": pd.DataFrame(history),
        "feature_importance": pd.DataFrame(importance),
        "folds": pd.DataFrame(folds),
    }


@pytest.fixture
def detailed(store, example_request):
    key, _ = store.reserve(example_request, PLAN)

    def finish():
        result = TaskResult({"test/units_mae": 0.5}, tables=_tables())
        store.persist(key, example_request, result, plan=PLAN)

    return key, finish


def test_settings_are_visible_from_the_start(store, provider, detailed):
    key, _ = detailed
    start(store, provider, key)
    settings = provider.client.runs_by_id[key].config["settings"]
    assert settings["estimator"]["parameters"]["depth"] == 4
    assert settings["features"] == ["visits", "price"]
    assert settings["trainer"]["seed"] == 42 and settings["task"] == {"folds": 2}
    text = json.dumps(settings)
    assert "private-value" not in text and "private-bucket" not in text


def test_finished_run_has_curves_importance_and_folds(store, provider, detailed):
    key, finish = detailed
    start(store, provider, key)
    finish()
    assert publish(store, provider, key)["status"] == "confirmed"
    run = provider.client.runs_by_id[key]
    curves = [row for row in run.logs if "iteration" in row]
    assert curves == [
        {"iteration": 1, "curves/train/MAE": 3.0, "curves/validation/MAE": 4.0},
        {"iteration": 2, "curves/train/MAE": 2.0, "curves/validation/MAE": 3.5},
    ]
    assert ("curves/*", "iteration") in run.axes
    logged = {k: v for row in run.logs if "iteration" not in row for k, v in row.items()}
    assert logged["feature_importance"]["feature"].tolist() == ["price", "visits"]
    assert logged["feature_importance_chart"][0] == "bar"
    assert logged["folds"]["test/units_mae"].tolist() == [0.5, 1.5]
    # The verified record is unchanged, so earlier publications stay valid.
    assert "settings" not in json.loads(run.config["record"])


def test_each_task_result_has_its_own_table(store, provider, example_request):
    tables = {
        "curve": pd.DataFrame({"value": [1, 2], "validation/mae": [0.5, 0.4]}),
        "selection": pd.DataFrame({"n_features": [2], "features": [["price", "visits"]]}),
    }
    key, _ = store.reserve(replace(example_request, task="validation_curves"), PLAN)
    result = TaskResult({"test/units_mae": 0.5}, tables=tables)
    store.persist(key, replace(example_request, task="validation_curves"), result, plan=PLAN)
    assert publish(store, provider, key)["status"] == "confirmed"
    logged = {k: v for row in provider.client.runs_by_id[key].logs for k, v in row.items()}
    assert logged["results/curve"]["validation/mae"].tolist() == [0.5, 0.4]
    assert logged["results/selection"]["features"].tolist() == ['["price","visits"]']


def test_each_fold_has_its_own_curve(store, provider, example_request):
    history = pd.concat([_tables()["training_history"].assign(fold=i) for i in range(2)])
    key, _ = store.reserve(example_request, PLAN)
    result = TaskResult({}, tables={"training_history": history.reset_index(drop=True)})
    store.persist(key, example_request, result, plan=PLAN)
    publish(store, provider, key)
    names = set().union(*provider.client.runs_by_id[key].logs) - {"iteration"}
    assert names == {
        f"curves/train/fold-{i}/{split}/MAE" for i in range(2) for split in ("train", "validation")
    }


def test_details_never_block_the_scores(store, provider, detailed, monkeypatch, caplog):
    key, finish = detailed
    finish()

    def broken(**kwargs):
        raise TypeError("private details")

    monkeypatch.setattr(provider.client, "Table", broken)
    assert publish(store, provider, key)["status"] == "confirmed"
    assert "TypeError" in caplog.text and "private details" not in caplog.text


def test_interrupted_run_gets_its_details_later(store, provider, detailed):
    key, finish = detailed
    start(store, provider, key)
    finish()
    provider.client.runs_by_id[key].state = "crashed"
    later = WandbTracker(client=provider.client)
    assert publish(store, later, key)["status"] == "confirmed"
    run = provider.client.runs_by_id[key]
    assert run.config["settings"]["estimator"]["name"] == "catboost" and run.logs


def test_details_shown_before_the_summary_are_a_delay(store, provider, detailed):
    key, finish = detailed
    finish()
    assert publish(store, provider, key)["status"] == "confirmed"
    run = provider.client.runs_by_id[key]
    final = run.summary
    run.summary = {"_step": 2, "iteration": 2, "curves/train/MAE": 2.0, "folds": {}}
    assert reconcile(store, provider, key)["status"] == "pending"
    run.summary = final
    assert reconcile(store, provider, key)["status"] == "confirmed"


def test_a_sagemaker_job_keeps_our_run_id(store, provider, detailed, monkeypatch):
    monkeypatch.setenv("TRAINING_JOB_NAME", "ml-job")
    key, finish = detailed
    assert start(store, provider, key) is None
    finish()
    assert publish(store, provider, key)["status"] == "confirmed"
    assert list(provider.client.runs_by_id) == [key]

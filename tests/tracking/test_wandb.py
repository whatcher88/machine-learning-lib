import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace

import pytest

from machine_learning_lib.tracking import WandbTracker, publish, reconcile


class FakeClient:
    default_entity = "team"

    def __init__(self):
        self.runs_by_id = {}
        self.starts = []
        self.artifacts = []

    def Api(self):
        return self

    def runs(self, path, *, filters):
        assert path == "team/example"
        key = filters["name"]
        return [self.runs_by_id[key]] if key in self.runs_by_id else []

    def init(self, **kwargs):
        self.starts.append(kwargs)
        key = kwargs["id"]
        assert kwargs["resume"] == ("must" if key in self.runs_by_id else "never")
        run = SimpleNamespace(**kwargs, summary={}, state="running")

        def finish(exit_code):
            run.state = "failed" if exit_code else "finished"

        run.finish = finish
        run.log_artifact = lambda artifact: artifact
        self.runs_by_id[key] = run
        return run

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
            wait=lambda: SimpleNamespace(qualified_name=f"team/example/{name}:v0"),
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
    assert "private-value" not in json.dumps(run.config) and "row-1" not in json.dumps(
        run.config
    )
    remote = provider.lookup("example", key)
    for field in (
        "actor",
        "git_revision",
        "package_versions",
        "parent_run_id",
        "hypothesis",
    ):
        assert remote[field] == plan[field]
    assert remote["seed"] == 42 and remote["resource_usage"] == {"cpu": 2}
    assert run.summary["cost"] == 1.2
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

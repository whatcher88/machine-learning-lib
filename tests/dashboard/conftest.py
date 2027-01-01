"""A fake W&B that the real tracker writes to and the dashboard reads back."""

import json
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from machine_learning_lib.evaluation import segment_definition
from machine_learning_lib.results import ResultStore
from machine_learning_lib.tracking import WandbTracker, publish
from machine_learning_lib.tracking.records import segments_id
from machine_learning_lib.types import Headline, TaskResult


class FakeRun:
    def __init__(self, options):
        self.id = options["id"]
        self.name, self.group, self.job_type = options["name"], options["group"], options["job_type"]
        self.config = _Config(options["config"])
        self.summary, self.rows, self.files = {}, [], {}
        self.state, self.created_at = "running", "2026-01-01T00:00:00Z"

    def define_metric(self, name, step_metric=None):
        pass

    def log(self, row):
        stored = {}
        for name, value in row.items():
            if isinstance(value, pd.DataFrame):
                path = f"media/table/{name}.table.json"
                self.files[path] = value.to_json(orient="split", index=False)
                value = {"_type": "table-file", "path": path}
            stored[name] = value
        self.rows.append(stored)
        self.summary.update(stored)

    def log_artifact(self, artifact):
        return artifact

    def finish(self, exit_code):
        self.state = "failed" if exit_code else "finished"

    def scan_history(self):
        """W&B fills the missing columns of a row with None."""
        columns = {name for row in self.rows for name in row}
        return iter([{**dict.fromkeys(columns), **row} for row in self.rows])

    def file(self, path):
        def download(root, replace):
            target = Path(root) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.files[path])
            return target.open()

        return SimpleNamespace(download=download)


class _Config(dict):
    def update(self, values, allow_val_change=False):
        super().update(values)


class FakeClient:
    default_entity = "team"

    def __init__(self):
        self.runs_by_id = {}

    def Api(self):
        return self

    def runs(self, path, filters=None):
        assert path == "team/shop"
        runs = list(self.runs_by_id.values())
        return [r for r in runs if filters is None or r.id == filters["name"]]

    def init(self, **options):
        run = self.runs_by_id[options["id"]] = FakeRun(options)
        return run

    def Table(self, *, dataframe, allow_mixed_types):
        return dataframe

    plot = SimpleNamespace(bar=lambda table, label, value, title: "chart")

    def Artifact(self, name, *, type):
        version = SimpleNamespace(qualified_name=f"team/shop/{name}:v0")
        return SimpleNamespace(new_file=lambda *a, **k: StringIO(), wait=lambda: version)


@pytest.fixture
def client():
    return FakeClient()


@pytest.fixture
def store(tmp_path):
    return ResultStore(tmp_path / "local.duckdb", "example")


@pytest.fixture
def history():
    """Build training curves with the given number of steps."""

    def build(steps=3):
        return pd.DataFrame(
            {"point_id": "train", "fold": 0, "split": split, "metric": "MAE", "step": i, "value": i + gap}
            for split, gap in (("train", 0.0), ("validation", 1.0))
            for i in range(1, steps + 1)
        )

    return build


@pytest.fixture
def add(store, client, example_request):
    """Save one finished run and publish it with the real tracker."""
    tracker = WandbTracker(entity="team", project="shop", client=client)

    def save(run_id, value, *, template="base", task="train", **changes):
        options = {
            "eligible": True,
            "reason": None,
            "key": "same-rules",
            "leaderboard": "units",
            "version": 1,
            "metrics": {},
            "tables": {},
            "learning_rate": 0.1,
            "experiment": "exp-one",
            "optimize": "units_mae",
            "direction": "min",
            "tie_break": [],
            "definitions": {},
            **changes,
        }
        plan = {
            "agent": "me",
            "hypothesis": "Does it help?",
            "leaderboard": {"name": options["leaderboard"], "version": options["version"]},
            "log_to_leaderboard": options["eligible"],
            "experiment_id": options["experiment"],
            "fingerprints": {"scoring": "rows"},
            "problem": "regression",
            "dataset": {"features": ["visits", "price"]},
            "pipeline": {
                "estimator": {
                    "name": "catboost_regressor",
                    "parameters": {"learning_rate": options["learning_rate"]},
                }
            },
            "trainer": {"seed": 1, "learning_rate": 0.001, "tie_break": options["tie_break"]},
            "metric_definitions": options["definitions"],
            "evaluation": [{"name": "mae", "parameters": {}}, {"name": "r2", "parameters": {}}],
        }
        metric = options["optimize"]
        headline = Headline(
            metric, value, options["direction"], task, "single", 1, None,
            options["key"] if options["eligible"] else None,
        )
        request = replace(example_request, model_name=template, task=task, request_id=run_id)
        result = TaskResult(
            {f"test/{metric}": value, **options["metrics"]},
            selected_point=task,
            headline=headline,
            tables=options["tables"],
            diagnostics={"ranking": {"eligible": options["eligible"], "reason": options["reason"]}},
        )
        store.persist(run_id, request, result, plan=plan)
        assert publish(store, tracker, run_id)["status"] == "confirmed"
        return client.runs_by_id[run_id]

    def segments(run_id, segments, scores):
        """Save and publish a report. scores has one part for "all" and one for each segment."""
        definition = segment_definition(segments.items())
        rows = []
        for name in ("all", *segments):
            count, actual, predicted, metrics = scores[name]
            part = {"dimension": "all" if name == "all" else "segment", "label": name}
            part |= {"rows": count, "actual": actual, "predicted": predicted}
            for metric, value in metrics.items():
                status = "undefined" if value is None else "ok"
                rows.append({**part, "metric": metric, "value": value, "status": status, "reason": None})
        table = pd.DataFrame(rows).assign(definition_digest=definition)
        store.save_segment_scores(run_id, table)
        assert publish(store, tracker, run_id, definition=definition)["status"] == "confirmed"
        return client.runs_by_id[segments_id(store, run_id, definition)]

    save.segments = segments
    save.finding = lambda run_id, **finding: publish(
        store,
        tracker,
        run_id,
        finding_id=store.record_finding(run_id, {"author": "me", **finding})["finding_id"],
    )
    return save


@pytest.fixture
def page_data():
    def read(path):
        text = Path(path).read_text()
        body = text.split('id="data">', 1)[1].split("</script>", 1)[0]
        return json.loads(body)

    return read

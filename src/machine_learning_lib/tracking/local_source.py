"""Read verified, completed runs from another trusted local project store."""

import json

from pydantic import TypeAdapter

from ..results import ResultStore
from ..types import ResolvedRequest, TaskResult
from .sync import StagedRun


def local_ids(store, template, task=None):
    with store._connection() as db:
        rows = db.execute(
            "SELECT run_id FROM runs WHERE template=? AND status='completed' "
            "AND (? IS NULL OR task=?) ORDER BY finished_at, run_id",
            [template, task, task],
        ).fetchall()
    return [r[0] for r in rows]


class LocalSource:
    def __init__(self, store: ResultStore):
        self.store = store

    def discover(self, *, template, task):
        return local_ids(self.store, template, task)

    def manifest(self, run_id):
        return self.store.get_manifest(run_id)

    def findings(self, run_id):
        return self.store.findings(run_id)

    def fetch(self, run_id):
        plan = self.store.get_plan(run_id)
        request = TypeAdapter(ResolvedRequest).validate_json(json.dumps(plan), strict=True)
        run = self.store.get_run(run_id)
        tables = {name: run.table(name) for name in run.artifacts if name != "model"}
        result = TaskResult(
            run.metrics, tables, run.diagnostics, run.selected_point, headline=run.headline
        )
        archive = self.store.read_archive(run_id) if run.model_uri else None
        return StagedRun(request, result, plan=plan, archive=archive)

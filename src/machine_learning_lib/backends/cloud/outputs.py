"""Publish one verified run and adapt its versioned outputs to the normal sync path."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, NonNegativeInt, TypeAdapter

from ...results import ResultStore
from ...results._tables import digest
from ...tracking import StagedRun
from ...tracking.local_source import LocalSource
from ...types import ResolvedRequest
from ..exchange import read_result, write_result
from .objects import ArtifactStore, Inputs, ObjectRef
from .request import Identifier, Record


class TableOutput(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    name: str
    rows: NonNegativeInt
    object: ObjectRef


class Completion(Record):
    """Transport hashes protect files. The DuckDB receipt protects their logical contents."""

    inputs: Inputs
    template: str
    receipt: dict
    summary: ObjectRef
    tables: tuple[TableOutput, ...]
    model: ObjectRef | None

    def check(self, project: str, run_id: str) -> None:
        job = self.inputs.request
        receipt = self.receipt
        if (
            job.project_name != project
            or job.run_id != run_id
            or receipt["project_name"] != project
            or receipt["run_id"] != run_id
            or receipt["request_id"] != job.request_id
            or receipt["attempt"] != job.attempt
            or receipt["retry_of"] != job.retry_of
        ):
            raise ValueError("Completion has a different owner or request")
        if not isinstance(receipt.get("finished_at"), str) or not receipt["finished_at"]:
            raise ValueError("Missing completion time")
        outputs = receipt["outputs"]
        names = {table.name for table in self.tables}
        if len(names) != len(self.tables) or names != outputs.keys() - {"model"}:
            raise ValueError("Incomplete or duplicate table set")
        for table in self.tables:
            if outputs[table.name]["row_count"] != table.rows:
                raise ValueError("Output row count differs from receipt")
        if (self.model is not None) != ("model" in outputs) or (receipt["task"] == "train") != (
            "model" in outputs
        ):
            raise ValueError("Inconsistent model output")
        if self.model and self.model.sha256 != outputs["model"]["sha256"]:
            raise ValueError("Model differs from receipt")


def publish_outputs(store: ArtifactStore, inputs: Inputs, worker: ResultStore) -> Completion:
    """Verify the training worker's committed outputs before making discovery possible."""
    job = inputs.request
    prefix = job.prefix
    if Inputs.model_validate_json(store.get(prefix + "request.json")) != inputs:
        raise ValueError("Training inputs changed")
    job.verify(worker.get_plan(job.run_id))
    receipt = worker.get_manifest(job.run_id)
    staged = LocalSource(worker).fetch(job.run_id)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        write_result(work, staged.result)
        tables = []
        for i, (name, frame) in enumerate(staged.result.tables.items()):
            filename = f"table-{i}.parquet"
            obj = ObjectRef.write(store, prefix + filename, (work / filename).read_bytes())
            tables.append(TableOutput(name=name, rows=len(frame), object=obj))
        summary = ObjectRef.write(
            store, prefix + "summary.json", (work / "result.json").read_bytes()
        )
    model = None
    if staged.archive is not None:
        model = ObjectRef.write(store, prefix + "model.tar.gz", staged.archive)
    completion = Completion(
        schema_version=1,
        inputs=inputs,
        template=staged.request.model_name,
        receipt=receipt,
        summary=summary,
        tables=tuple(tables),
        model=model,
    )
    completion.check(worker.project_name, job.run_id)
    ObjectRef.write(store, prefix + "manifest.json", completion.model_dump_json().encode())
    return completion


class CloudSource:
    """Read only from a trusted project store. Never execute or load model code."""

    def __init__(self, store: ArtifactStore, *, project_name: str):
        self.store = store
        self.project_name = TypeAdapter(Identifier).validate_python(project_name)
        self.root = f"projects/{self.project_name}/runs/"

    def _completion(self, run_id: str) -> Completion:
        TypeAdapter(Identifier).validate_python(run_id)
        manifest = self.store.get(self.root + run_id + "/manifest.json")
        record = Completion.model_validate_json(manifest)
        record.check(self.project_name, run_id)
        return record

    def _scope(self, run_id: str) -> tuple[str, str, str]:
        try:
            record = self._completion(run_id)
            return record.template, record.receipt["task"], record.receipt["finished_at"]
        except Exception:  # noqa: BLE001 - recover scope from the independent input record
            prefix = self.root + run_id + "/"
            inputs = Inputs.model_validate_json(self.store.get(prefix + "request.json"))
            if inputs.request.prefix != prefix:
                raise ValueError("Unexpected request owner") from None
            plan = inputs.read_plan(self.store)
            return plan["model_name"], plan["task"], ""

    def discover(self, *, template: str, task: str | None):
        records = []
        for key in self.store.keys(self.root):
            parts = key.removeprefix(self.root).split("/")
            if len(parts) != 2 or parts[1] != "manifest.json":
                continue
            run_id = parts[0]
            try:
                TypeAdapter(Identifier).validate_python(run_id)
            except ValueError:
                continue
            try:
                model, kind, finished = self._scope(run_id)
            except Exception:  # noqa: BLE001 - per-ID sync verifies scope and reports pending
                records.append(("", run_id))
                continue
            if model == template and (task is None or kind == task):
                records.append((finished, run_id))
        return [key for _, key in sorted(records)]

    def manifest(self, run_id: str) -> dict:
        record = self._completion(run_id)
        return {**record.receipt, "transport_sha256": digest(record.model_dump(mode="json"))}

    def findings(self, run_id: str):
        TypeAdapter(Identifier).validate_python(run_id)
        prefix = self.root + run_id + "/findings/"
        return [json.loads(self.store.get(key)) for key in sorted(self.store.keys(prefix))]

    def fetch(self, run_id: str) -> StagedRun:
        record = self._completion(run_id)
        prefix = record.inputs.request.prefix
        if Inputs.model_validate_json(self.store.get(prefix + "request.json")) != record.inputs:
            raise ValueError("Completion does not match the staged request")
        plan = record.inputs.read_plan(self.store)
        request = TypeAdapter(ResolvedRequest).validate_json(json.dumps(plan), strict=True)
        if request.model_name != record.template:
            raise ValueError("Completion has the wrong template")
        with TemporaryDirectory() as directory:
            work = Path(directory)
            summary = record.summary.read(self.store, prefix + "summary.json")
            if [d["name"] for d in json.loads(summary)["tables"]] != [
                t.name for t in record.tables
            ]:
                raise ValueError("Summary and published tables differ")
            (work / "result.json").write_bytes(summary)
            for i, table in enumerate(record.tables):
                name = f"table-{i}.parquet"
                (work / name).write_bytes(table.object.read(self.store, prefix + name))
            result = read_result(work)
        archive = record.model.read(self.store, prefix + "model.tar.gz") if record.model else None
        return StagedRun(request, result, plan=plan, archive=archive)

"""The local project store and transactional import boundary."""

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pandas as pd

from ..config._identity import _without_credentials, request_body
from ..types import Artifact, Headline, ResolvedRequest, RunResult, TaskResult
from . import _artifacts, _experiments, _packages, _receipts, _segments, _tables
from ._attempts import RunAssignment
from ._database import connection
from ._tables import Table, canonical, digest


class RunInProgress(RuntimeError):
    """Another submitter already acquired this request."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        super().__init__(f"Run {run_id} is already in progress")


def _request(request: ResolvedRequest, plan: dict | None):
    body = _without_credentials(request_body(request))
    if plan is None:
        plan = body
    plan = _without_credentials(plan)
    for key in ("request_id", "project_name", "model_name", "task", "profile", "backend"):
        if key in plan and plan[key] != body[key]:
            raise ValueError(f"Plan and request disagree on {key}")
    # The library of an older image reads the plan into a request without the segments. The
    # plan is digested too and has them, so both sides of a job agree and a change still counts.
    if (body.get("board") or {}).get("segments"):
        body = {**body, "board": {k: v for k, v in body["board"].items() if k != "segments"}}
    return plan, digest([body, plan])


def _prepare(result: TaskResult, archive: bytes | None):
    if result.schema_version != 1:
        raise ValueError("Unsupported task result version")
    if result.model is not None and archive is None:
        raise ValueError("A fitted model requires its archive")
    if archive is not None and (not isinstance(archive, bytes) or not archive):
        raise ValueError("Expected nonempty immutable model archive bytes")
    for key, value in result.metrics.items():
        if not key or not math.isfinite(value):
            raise ValueError(f"Invalid metric {key!r}")
    if (
        "model" in result.tables
        or len({k.casefold() for k in result.tables}) != len(result.tables)
        or not all(result.tables)
    ):
        raise ValueError("Expected unique named result tables distinct from model")
    if _segments.TABLE in {k.casefold() for k in result.tables}:
        raise ValueError(
            f"A result table cannot be named {_segments.TABLE}: "
            "the store keeps the scores by segment under that name"
        )
    tables = {key: Table.prepare(frame) for key, frame in result.tables.items()}
    outputs = {
        k: {
            "format": "duckdb",
            "sha256": t.sha256,
            "size_bytes": t.size,
            "row_count": t.descriptor["row_count"],
        }
        for k, t in tables.items()
    }
    if archive is not None:
        outputs["model"] = {
            "format": "tar.gz",
            "sha256": sha256(archive).hexdigest(),
            "size_bytes": len(archive),
        }
    summary = {
        "schema_version": result.schema_version,
        "selected_point": result.selected_point,
        "metrics": dict(result.metrics),
        "diagnostics": dict(result.diagnostics),
        "outputs": outputs,
    }
    if result.headline is not None:
        summary["headline"] = asdict(result.headline)
    return tables, summary


def _get_run(db, store, run_id: str) -> RunResult:
    row = db.execute(
        """
        SELECT request_id, project_name, template, task, profile, backend, status, summary, failure,
               experiment_id FROM runs WHERE run_id=?
    """,
        [run_id],
    ).fetchone()
    if not row:
        raise KeyError(f"Unknown run {run_id!r}")
    request_id, project, template, task, profile, backend, status, summary, failure, exp_id = row
    metadata = json.loads(summary) if summary else {}
    metrics = db.execute(
        "SELECT split, metric, value FROM metrics WHERE run_id=?", [run_id]
    ).fetchall()
    outputs = db.execute(
        """
        SELECT output_key, format, sha256, size_bytes FROM artifacts WHERE run_id=?
    """,
        [run_id],
    ).fetchall()
    artifacts = {key: Artifact(fmt, sha, size) for key, fmt, sha, size in outputs}
    return RunResult(
        run_id=run_id,
        request_id=request_id,
        experiment_id=exp_id,
        project_name=project,
        template=template,
        task=task,
        profile=profile,
        backend=backend,
        status=status,
        metrics={
            f"{split}/{metric}" if split else metric: value for split, metric, value in metrics
        },
        artifacts=artifacts,
        table=partial(store.read_table, run_id),
        model_uri=f"duckdb://results/{run_id}/model" if "model" in artifacts else None,
        selected_point=metadata.get("selected_point"),
        headline=Headline(**metadata["headline"]) if metadata.get("headline") else None,
        diagnostics={"failure": failure} if failure else metadata.get("diagnostics", {}),
    )


def _insert_run(
    db, run_id, request, plan, request_hash, *, attempt=1, retry_of=None, importing=False
):
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]*", run_id):
        raise ValueError("Expected a valid run ID")
    experiment_id = _experiments.attach(db, request, plan, importing=importing)
    db.execute(
        """
        INSERT INTO runs (run_id, request_id, request_hash, project_name, template, task,
                          profile, backend, status, plan, scoring_fingerprint, attempt, retry_of,
                          experiment_id, uses_test)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, ?)
    """,
        [
            run_id,
            request.request_id,
            request_hash,
            request.project_name,
            request.model_name,
            request.task,
            request.profile,
            request.backend,
            canonical(plan),
            plan.get("fingerprints", {}).get("scoring"),
            attempt,
            retry_of,
            experiment_id,
            _experiments.uses_test(request),
        ],
    )


def _write_result(db, request, run_id, tables, summary, archive, chunk_size, origin):
    for key, value in summary["metrics"].items():
        split, separator, metric = key.partition("/")
        if not separator:
            split, metric = "", key
        direction = request.trainer.direction if request.trainer.optimize == metric else None
        db.execute(
            "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)", [run_id, split, metric, value, direction]
        )
    for key, output in summary["outputs"].items():
        count = 0
        if key == "model":
            count = _artifacts.write_archive(db, archive, output["sha256"], chunk_size)
        else:
            tables[key].write(db, run_id, key)
        db.execute(
            "INSERT INTO artifacts VALUES (?, ?, ?, ?, ?, ?, ?)",
            [run_id, key, output["format"], output["sha256"], output["size_bytes"], count, origin],
        )
    db.execute(
        """
        UPDATE runs SET status='completed', finished_at=current_timestamp, summary=? WHERE run_id=?
    """,
        [canonical(summary), run_id],
    )


class ResultStore:
    """Each operation opens one short transaction and closes it before returning."""

    def __init__(self, path: Path, project_name: str, *, chunk_size: int = 4 * 1024 * 1024):
        if not project_name or type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("Expected a project name and positive chunk size")
        self.path = Path(path).resolve()
        self.project_name = project_name
        self.chunk_size = chunk_size

    def _connection(self, *, write=False):
        return connection(self.path, self.project_name, write=write)

    def _check_owner(self, request):
        if request.project_name != self.project_name:
            raise ValueError("Request belongs to a different project")
        if not request.request_id.strip():
            raise ValueError("Expected a nonempty request ID")

    def reserve(
        self,
        request: ResolvedRequest,
        plan: dict,
        *,
        retry_failed: bool = False,
        assigned: RunAssignment | None = None,
    ) -> tuple[str, bool]:
        """Acquire the one execution slot for this request or return its final run."""
        self._check_owner(request)
        plan, request_hash = _request(request, plan)
        with self._connection(write=True) as db:
            if assigned:
                if request.backend != "sagemaker" or retry_failed:
                    raise ValueError("Only a staged cloud worker can supply an attempt")
                run_id, attempt, retry_of = assigned.run_id, assigned.attempt, assigned.retry_of
                status = assigned.check_history(db, request.request_id, request_hash)
                if status == "running":
                    raise RunInProgress(run_id)
                if status:
                    return run_id, False
            else:
                row = db.execute(
                    "SELECT run_id, request_hash, status, attempt FROM runs "
                    "WHERE request_id=? ORDER BY attempt DESC LIMIT 1",
                    [request.request_id],
                ).fetchone()
                retry_of, attempt = None, 1
                if row:
                    previous_id, previous, status, number = row
                    if previous != request_hash:
                        raise ValueError("Conflicting body for an existing request ID")
                    if status == "running":
                        raise RunInProgress(previous_id)
                    if status != "failed" or not retry_failed:
                        return previous_id, False
                    retry_of, attempt = previous_id, number + 1
                run_id = f"{request.task}-{uuid4().hex}"
            if "ranking_reference" in plan:
                from ._ranking import reserve_attempt

                reserve_attempt(db, plan, run_id, retry_of)
            _insert_run(db, run_id, request, plan, request_hash, attempt=attempt, retry_of=retry_of)
            return run_id, True

    def fail(self, run_id: str, reason: str) -> None:
        with self._connection(write=True) as db:
            row = db.execute(
                """
                UPDATE runs SET status='failed', failure=?, finished_at=current_timestamp
                WHERE run_id=? AND status='running' RETURNING plan
            """,
                [reason, run_id],
            ).fetchone()
            if not row:
                raise ValueError(f"Run {run_id!r} is not running")
            if "ranking_reference" in json.loads(row[0]):
                from ..ranking import fail

                fail(db, run_id)
            db.execute(
                "INSERT INTO attempt_failures(event_id, run_id, reason) VALUES (?, ?, ?)",
                [uuid4().hex, run_id, reason],
            )

    def persist(
        self,
        run_id: str,
        request: ResolvedRequest,
        result: TaskResult,
        *,
        archive: bytes | None = None,
        plan: dict | None = None,
        scoring_fingerprints: tuple[str, ...] = (),
    ) -> RunResult:
        self._check_owner(request)
        plan, request_hash = _request(request, plan)
        tables, summary = _prepare(result, archive)
        with self._connection(write=True) as db:
            if "ranking_reference" in plan:
                from ._ranking import seal_attempt

                seal_attempt(db, plan, run_id, result, summary, scoring_fingerprints)
            if self._commit(
                db, run_id, request, request_hash, plan, tables, summary, archive, "local"
            ):
                _segments.save_run(db, run_id, plan, result)
            return _get_run(db, self, run_id)

    def _commit(
        self,
        db,
        run_id,
        request,
        request_hash,
        plan,
        tables,
        summary,
        archive,
        origin,
        *,
        assigned=None,
    ):
        if request.task != "train" and archive is not None:
            raise ValueError("Only train runs can publish a model archive")
        match = db.execute(
            "SELECT request_hash, status, summary FROM runs WHERE run_id=?", [run_id]
        ).fetchone()
        if not match:
            if (
                not assigned
                and db.execute(
                    "SELECT 1 FROM runs WHERE request_id=?", [request.request_id]
                ).fetchone()
            ):
                raise ValueError("Run ID or request ID conflict")
            record = (
                summary["diagnostics"]["ranking"]
                if origin == "sync" and "ranking_reference" in plan
                else {}
            )
            _insert_run(
                db,
                run_id,
                request,
                plan,
                request_hash,
                attempt=assigned.attempt if assigned else record.get("attempt", 1),
                retry_of=assigned.retry_of if assigned else record.get("retry_of"),
                importing=origin == "sync",
            )
        else:
            previous, status, previous_summary = match
            if previous != request_hash:
                raise ValueError("Run ID or request ID conflict")
            if status == "completed":
                if previous_summary != canonical(summary):
                    raise ValueError("Finalized run output conflict")
                return False
            if status == "failed" or origin != "local":
                raise ValueError(f"Cannot publish over a {status} run")
        _write_result(db, request, run_id, tables, summary, archive, self.chunk_size, origin)
        return True

    def get_run(self, run_id: str) -> RunResult:
        with self._connection() as db:
            return _get_run(db, self, run_id)

    def get_plan(self, run_id: str) -> dict:
        with self._connection() as db:
            plan = db.execute("SELECT plan FROM runs WHERE run_id=?", [run_id]).fetchone()
            if not plan:
                raise KeyError(f"Unknown run {run_id!r}")
            return json.loads(plan[0])

    def get_diagnostics(self, run_id: str) -> dict:
        return dict(self.get_run(run_id).diagnostics)

    def table_descriptors(self, run_id: str) -> dict:
        with self._connection() as db:
            rows = db.execute(
                "SELECT output_key, descriptor FROM task_tables WHERE run_id=?", [run_id]
            ).fetchall()
            return {key: json.loads(descriptor) for key, descriptor in rows}

    def read_table(self, run_id: str, key: str, *, dimension: str | None = None):
        with self._connection() as db:
            frame = _tables.read_table(db, run_id, key)
        if dimension is None:
            return frame
        if key != "segments" or "dimension" not in frame:
            raise ValueError("Only segment reports can be filtered by dimension")
        keep = frame["dimension"].eq(dimension)
        if not keep.any():
            raise KeyError(f"Unknown dimension {dimension!r}")
        return frame.loc[keep]

    def save_segment_scores(self, run_id: str, table: pd.DataFrame) -> None:
        """Replace the report of a run under the definition of its segments table."""
        with self._connection(write=True) as db:
            _segments.save(db, run_id, table)

    def segment_scores(self, run_ids: Sequence[str], definition: str) -> pd.DataFrame:
        """The scores by segment of the runs that have a report of this definition."""
        if not self.path.is_file():
            return _segments.read(None, run_ids, definition)
        with self._connection() as db:
            return _segments.read(db, run_ids, definition)

    def segment_reports(self, run_id: str | None = None) -> list[tuple[str, str]]:
        """The run and the definition of every saved report, or of those of one run."""
        if not self.path.is_file():
            return []
        with self._connection() as db:
            return _segments.reports(db, run_id)

    def entry_origins(self, run_ids: Sequence[str]) -> dict[str, tuple[str | None, str | None]]:
        """The kind of entry and the estimator that the plan of each run names, if it does."""
        with self._connection() as db:
            # A plan can hold every scored key, so only the two names are read.
            rows = db.execute(
                """
                SELECT run_id, json_extract_string(plan, '$.entry.kind'),
                    json_extract_string(plan, '$.pipeline.estimator.name')
                FROM runs WHERE list_contains(?::VARCHAR[], run_id)
            """,
                [list(run_ids)],
            ).fetchall()
        return {run_id: (kind, estimator) for run_id, kind, estimator in rows}

    def metric_directions(self, run_ids: Sequence[str]) -> dict[str, str | None]:
        """min or max of each metric that the plans of the runs define, else None.

        The first run of run_ids that has a metric says its direction.
        """
        with self._connection() as db:
            # A plan can hold every scored key, so only the definitions are read.
            rows = db.execute(
                """
                SELECT run_id, json_extract(plan, '$.metric_definitions')::VARCHAR
                FROM runs WHERE list_contains(?::VARCHAR[], run_id)
            """,
                [list(run_ids)],
            ).fetchall()
        saved = dict(rows)
        found = {}
        for run_id in run_ids:
            for name, rule in (json.loads(saved.get(run_id) or "null") or {}).items():
                found.setdefault(name, rule.get("direction"))
        return found

    def trusted_digest(self, run_id: str) -> str:
        return self.get_run(run_id).artifacts["model"].sha256

    def is_trusted(self, sha256: str) -> bool:
        if not self.path.is_file():
            return False
        with self._connection() as db:
            return (
                db.execute(
                    """
                SELECT 1 FROM artifacts JOIN runs USING (run_id)
                WHERE output_key='model' AND sha256=? AND status='completed' LIMIT 1
            """,
                    [sha256],
                ).fetchone()
                is not None
            )

    def trained_runs(self, sha256: str) -> list[str]:
        """Return the completed runs that produced exactly this model file."""
        with self._connection() as db:
            rows = db.execute(
                """
                SELECT run_id FROM artifacts JOIN runs USING (run_id)
                WHERE output_key='model' AND sha256=? AND status='completed' ORDER BY run_id
            """,
                [sha256],
            ).fetchall()
        return [run_id for (run_id,) in rows]

    def read_archive(self, run_id: str) -> bytes:
        with self._connection() as db:
            return _artifacts.read_archive(db, run_id)

    def save_package(
        self, name: str, document: bytes, archives: dict[str, bytes]
    ) -> tuple[int, str, bool]:
        """Save a package document and its model archives, each under its SHA-256.

        Return the version, the SHA-256 of the document and whether a version was added.
        A document equal to the newest version adds nothing.
        """
        with self._connection(write=True) as db:
            return _packages.save(db, name, document, archives, self.chunk_size)

    def read_package(self, name: str) -> tuple[int, bytes, dict[str, bytes]]:
        """The newest version of a package: its number, its document and its archives."""
        if not self.path.is_file():
            raise KeyError(f"No saved package {name!r}")
        with self._connection() as db:
            return _packages.read(db, name)

    def has_package(self, name: str) -> bool:
        if not self.path.is_file():
            return False
        with self._connection() as db:
            return _packages.newest(db, name) is not None

    def export_model(self, run_id: str, path: Path) -> Path:
        data = self.read_archive(run_id)
        with _artifacts.export_destination(Path(path)) as stream:
            stream.write(data)
        return Path(path)

    def export_table(self, run_id: str, key: str, path: Path, *, format: str | None = None) -> Path:
        path = Path(path)
        fmt = format or path.suffix.lstrip(".")
        frame = self.read_table(run_id, key)
        with _artifacts.export_destination(path) as stream:
            if fmt == "csv":
                frame.to_csv(stream, index=not isinstance(frame.index, pd.RangeIndex))
            elif fmt == "parquet":
                frame.to_parquet(stream)
            else:
                raise ValueError("Expected CSV or parquet export")
        return path

    def record_finding(self, run_id: str, finding: dict) -> dict:
        with self._connection(write=True) as db:
            return _receipts.record_finding(db, run_id, finding)

    def findings(self, run_id: str) -> list[dict]:
        with self._connection() as db:
            rows = db.execute(
                """
                SELECT report FROM findings WHERE run_id=? ORDER BY created_at, finding_id
            """,
                [run_id],
            ).fetchall()
            return [json.loads(report) for (report,) in rows]

    def get_manifest(self, run_id: str) -> dict:
        with self._connection() as db:
            return _receipts.manifest(db, run_id)

    def sync_state(self, run_id: str) -> dict | None:
        with self._connection() as db:
            row = db.execute(
                """
                SELECT manifest_sha256, revision, last_success::VARCHAR, last_error FROM sync_state WHERE run_id=?
            """,
                [run_id],
            ).fetchone()
            if not row:
                return None
            checksum, revision, success, error = row
            return {
                "manifest_sha256": checksum,
                "revision": revision,
                "last_error": error,
                "last_success": success,
            }

    def import_run(
        self,
        run_id: str,
        request: ResolvedRequest,
        result: TaskResult,
        *,
        manifest: dict,
        archive: bytes | None = None,
        plan: dict | None = None,
        findings=(),
    ) -> RunResult:
        """Import a trusted source manifest and already staged outputs as one transaction."""
        self._check_owner(request)
        try:
            plan, request_hash = _request(request, plan)
            tables, summary = _prepare(result, archive)
            source = json.loads(canonical(manifest))
            reports = list(findings)
            with self._connection(write=True) as db:
                _receipts.check_manifest(source, run_id, request, request_hash, summary)
                assigned = None
                if request.backend == "sagemaker" or "attempt" in source:
                    assigned = RunAssignment(run_id, source["attempt"], source["retry_of"])
                    assigned.check_history(db, request.request_id, request_hash)
                    if "ranking_reference" in plan:
                        ranked = summary["diagnostics"]["ranking"]
                        if (ranked["attempt"], ranked["retry_of"]) != (
                            assigned.attempt,
                            assigned.retry_of,
                        ):
                            raise ValueError("Ranking disagrees with the assigned attempt")
                created = self._commit(
                    db,
                    run_id,
                    request,
                    request_hash,
                    plan,
                    tables,
                    summary,
                    archive,
                    "sync",
                    assigned=assigned,
                )
                if created:
                    _segments.save_run(db, run_id, plan, result)
                    if "ranking_reference" in plan:
                        from ..ranking.ledger import import_attempt
                        from ._ranking import reference

                        import_attempt(
                            db, reference(plan), plan, run_id, result, source["started_at"]
                        )
                    db.execute(
                        "UPDATE runs SET started_at=?, finished_at=? WHERE run_id=?",
                        [source["started_at"], source["finished_at"], run_id],
                    )
                for finding in reports:
                    _receipts.record_finding(db, run_id, finding)
                _receipts.commit_receipt(db, source)
                return _get_run(db, self, run_id)
        except Exception as exc:
            # The original transaction has rolled back. Keep any previous verified
            # digest, revision and success time even when the new import failed.
            with self._connection(write=True) as db:
                db.execute(
                    """
                    INSERT INTO sync_state(run_id, last_error) VALUES (?, ?)
                    ON CONFLICT (run_id) DO UPDATE SET last_error=excluded.last_error
                """,
                    [run_id, str(exc)],
                )
            raise

"""Create-only reviews, independent of the completed run's immutable manifest."""

import json
from graphlib import TopologicalSorter

from pydantic import TypeAdapter

from ....config._identity import _without_credentials
from ....results._tables import canonical, digest
from ..objects import ObjectRef
from ..outputs import CloudSource
from ..request import Identifier
from .store import S3ArtifactStore, _error_code


class S3Source(CloudSource):
    """Keep the shared discovery and payload checks. Pin each late report separately."""

    store: S3ArtifactStore

    def _prefix(self, run_id: str) -> str:
        TypeAdapter(Identifier).validate_python(run_id)
        return self.root + run_id + "/findings/"

    def _key(self, run_id: str, finding_id: str) -> str:
        if not isinstance(finding_id, str) or not finding_id.strip():
            raise ValueError("Expected a finding ID")
        # Finding IDs are arbitrary strings in DuckDB, never path components.
        return self._prefix(run_id) + digest([self.project_name, run_id, finding_id]) + ".json"

    def _check(self, run_id: str, report: dict) -> str:
        if (
            report.get("run_id") != run_id
            or report.get("project_name", self.project_name) != self.project_name
        ):
            raise ValueError("Unexpected finding owner")
        if not (report.get("author") or report.get("agent")):
            raise ValueError("Expected an attributed finding")
        key = self._key(run_id, report.get("finding_id"))
        previous = report.get("supersedes")
        if previous is not None and self._key(run_id, previous) == key:
            raise ValueError("A finding cannot supersede itself")
        return key

    def publish_finding(self, run_id: str, finding: dict) -> ObjectRef:
        """Publish a recorded report from ml.report and return its exact revision."""
        report = _without_credentials({"run_id": run_id, **finding})
        key = self._check(run_id, report)
        self.manifest(run_id)
        if previous := report.get("supersedes"):
            try:
                self.store.reference(self._key(run_id, previous))
            except Exception as exc:
                if _error_code(exc) in {"404", "NoSuchKey", "NotFound"}:
                    raise ValueError("Expected a previous finding for the same run") from exc
                raise
        return ObjectRef.write(self.store, key, canonical(report).encode())

    def _read(self, run_id: str, key: str, ref: ObjectRef) -> dict:
        report = json.loads(ref.read(self.store, key))
        if not isinstance(report, dict) or self._check(run_id, report) != key:
            raise ValueError("Unexpected finding identity")
        return report

    def read_finding(self, run_id: str, finding_id: str, ref: ObjectRef) -> dict:
        """Read a previously returned pin, regardless of the current head."""
        return self._read(run_id, self._key(run_id, finding_id), ref)

    def findings(self, run_id: str) -> list[dict]:
        """Import corrections after their parents even if S3 returns the reverse order."""
        reports = {}
        order = TopologicalSorter()
        for key in self.store.keys(self._prefix(run_id)):
            report = self._read(run_id, key, self.store.reference(key))
            identity = report["finding_id"]
            reports[identity] = report
            previous = report.get("supersedes")
            order.add(identity, *([previous] if previous else []))
        return [reports[key] for key in order.static_order()]

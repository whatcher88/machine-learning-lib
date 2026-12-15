"""Optional W&B bridge. Importing tracking does not load the SDK or start a run."""

import os
import re

from ..results._tables import canonical, digest
from .publication import PublicationConflict


def _summary(record: dict) -> dict:
    """Visible columns are checked independently of the provider's config copy."""
    scalars = {
        key: record[key]
        for key in (
            "request_id",
            "experiment_id",
            "status",
            "failure",
            "selected_point",
            "source_run_id",
            "leaderboard",
            "leaderboard_version",
            "log_to_leaderboard",
            "actor",
            "agent",
            "duration_seconds",
            "cost",
            "finding_id",
        )
        if record.get(key) is not None
    }
    if record.get("ranking"):
        scalars.update({f"ranking/{k}": v for k, v in record["ranking"].items()})
    if record.get("finding"):
        scalars["finding/summary"] = record["finding"].get("conclusion", "")[:500]
    for name, value in (record["headline"] or {}).items():
        scalars[f"headline/{name}"] = value
    scalars["record_sha256"] = digest(record)
    for name, value in record["metrics"].items():
        if name in scalars or name.startswith(("headline/", "ranking/", "finding/")):
            raise ValueError(f"Reserved summary name {name!r}")
        scalars[name] = value
    return scalars


def _matches_summary(record, summary):
    expected = _summary(record)
    # Also reject injected decision columns on an unscored or failed attempt.
    for key in summary.keys() - expected.keys():
        if key.startswith(("headline/", "ranking/", "test/", "validation/")):
            return False
    if any(summary.get(key) != value for key, value in expected.items()):
        return False
    if record.get("finding"):
        reference = summary.get("finding/artifact", "")
        path = re.escape(f"{record['project_name']}/{record['run_id']}")
        return bool(re.fullmatch(rf"[^/]+/{path}:v[0-9]+", reference))
    return True


class WandbTracker:
    """Use with publish/reconcile. A supplied client implements the SDK surface."""

    def __init__(self, *, entity: str | None = None, client=None):
        self.entity = entity or os.environ.get("WANDB_ENTITY")
        self._client = client

    @property
    def client(self):
        if self._client is None:
            try:
                import wandb
            except ImportError as exc:
                raise ImportError("Install wandb to enable W&B tracking") from exc
            self._client = wandb
        return self._client

    def _remote(self, project_name, run_id):
        # Use a new API object on each read to avoid cached pre-write results.
        api = self.client.Api()
        entity = self.entity or api.default_entity
        if not entity:
            raise ValueError("A W&B entity is required")
        matches = list(api.runs(f"{entity}/{project_name}", filters={"name": run_id}))
        if not matches:
            return None
        if len(matches) != 1 or matches[0].id != run_id:
            raise PublicationConflict(run_id)
        return matches[0]

    def lookup(self, project_name: str, run_id: str) -> dict | None:
        remote = self._remote(project_name, run_id)
        if remote is None:
            return None
        record = remote.config.get("record")
        if (
            not isinstance(record, dict)
            or record.get("project_name") != project_name
            or record.get("run_id") != run_id
        ):
            raise PublicationConflict(run_id)
        if remote.state in ("running", "pending"):
            raise RuntimeError("W&B publication has not finished")
        summary = dict(remote.summary)
        if "record_sha256" not in summary and remote.state in ("crashed", "failed"):
            # A stopped writer may have reached init but never committed the summary.
            return None
        expected_state = "failed" if record["status"] == "failed" else "finished"
        if (
            summary.get("record_sha256") != digest(record)
            or remote.state != expected_state
            or remote.job_type != record["task"]
            or remote.group != record["template"]
            or not _matches_summary(record, summary)
        ):
            raise PublicationConflict(run_id)
        return record

    def write(self, record: dict) -> None:
        project, template = record["project_name"], record["template"]
        run_id, task = record["run_id"], record["task"]
        summary = _summary(record)
        remote = self._remote(project, run_id)
        if remote is not None and (
            remote.state not in ("crashed", "failed")
            or "record_sha256" in dict(remote.summary)
            or digest(remote.config.get("record")) != digest(record)
        ):
            raise PublicationConflict(run_id)
        tags = [str(record[k]) for k in ("dataset", "leaderboard") if record.get(k)]
        run = self.client.init(
            entity=self.entity,
            project=project,
            group=template,
            job_type=task,
            name=f"{template}-{task}",
            id=run_id,
            resume="must" if remote is not None else "never",
            reinit="create_new",
            tags=tags,
            config={"record": record},
        )
        try:
            if run.id != run_id:
                raise PublicationConflict(run_id)
            if finding := record.get("finding"):
                artifact = self.client.Artifact(run_id, type="finding")
                with artifact.new_file("finding.json", encoding="utf-8") as stream:
                    stream.write(canonical(finding))
                published = run.log_artifact(artifact).wait()
                summary["finding/artifact"] = published.qualified_name
            run.summary.update(summary)
        except BaseException:
            run.finish(exit_code=1)
            raise
        run.finish(exit_code=int(record["status"] == "failed"))

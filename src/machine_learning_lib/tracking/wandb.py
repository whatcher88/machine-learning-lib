"""Optional W&B bridge. Importing tracking does not load the SDK or start a run."""

import json
import logging
import os
import re

from ..results._tables import canonical, digest
from .details import RESULTS, curves
from .publication import PublicationConflict, PublicationDelay

_log = logging.getLogger(__name__)

# By default the client also uploads the Git remote, the command, the console output,
# the installed packages and details of the publishing machine.
_PRIVATE = {
    "console": "off",
    "disable_git": True,
    "disable_code": True,
    "disable_job_creation": True,
    "x_disable_meta": True,
    "x_disable_machine_info": True,
    "x_disable_stats": True,
    "x_save_requirements": False,
    # In a SageMaker job, the client would replace our run ID with one of its own.
    "sagemaker_disable": True,
}
_CHART_FEATURES = 20
# Summary keys that W&B fills by itself or from the details, never from the record.
_UNVERIFIED = ("_", "iteration", "curves/", "feature_importance", "folds", "results/")


def _summary(record: dict) -> dict:
    """Visible columns are checked independently of the provider's config copy."""
    scalars = {
        key: record[key]
        for key in (
            "request_id",
            "experiment_id",
            "hypothesis",
            "backend",
            "status",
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
    if outcome := record.get("experiment"):
        scalars["experiment/status"] = outcome["status"]
        scalars["experiment/summary"] = outcome["conclusion"][:500]
    for name, value in (record["headline"] or {}).items():
        scalars[f"headline/{name}"] = value
    scalars["record_sha256"] = digest(record)
    for name, value in record["metrics"].items():
        if name in scalars or name.startswith(("headline/", "ranking/", "finding/", "experiment/")):
            raise ValueError(f"Reserved summary name {name!r}")
        scalars[name] = value
    return scalars


def _matches_summary(record, summary, project):
    expected = _summary(record)
    # Also reject injected decision columns on an unscored or failed attempt.
    for key in summary.keys() - expected.keys():
        if key.startswith(("headline/", "ranking/", "test/", "validation/")):
            return False
    if any(summary.get(key) != value for key, value in expected.items()):
        return False
    if record.get("finding"):
        reference = summary.get("finding/artifact", "")
        path = re.escape(f"{project}/{record['run_id']}")
        return bool(re.fullmatch(rf"[^/]+/{path}:v[0-9]+", reference))
    return True


def _record(remote):
    try:
        # A report is kept under its own key, which a library from before them does not read.
        key = "record" if "record" in remote.config else "segments"
        return json.loads(remote.config[key])
    except (KeyError, TypeError, ValueError):
        return None


def _started(remote, project_name, run_id):
    """Check that an unfinished run was opened by start for this attempt."""
    return remote.config.get("started") == f"{project_name}/{run_id}"


def verified_record(remote, project_name: str, run_id: str, provider_project: str) -> dict | None:
    """Return a complete, unchanged record. None means that its writer stopped too early."""
    record = _record(remote)
    if record is None and _started(remote, project_name, run_id):
        if remote.state in ("crashed", "failed") and "record_sha256" not in dict(
            remote.summary
        ):
            return None
        raise PublicationDelay("W&B does not show a final record yet")
    if (
        not isinstance(record, dict)
        or record.get("project_name") != project_name
        or record.get("run_id") != run_id
    ):
        raise PublicationConflict(run_id)
    if remote.state in ("running", "pending"):
        raise PublicationDelay("W&B publication has not finished")
    summary = dict(remote.summary)
    if "record_sha256" not in summary and remote.state in ("crashed", "failed"):
        # A stopped writer may have reached init but never committed the summary.
        return None
    stale = "record_sha256" not in summary and _started(remote, project_name, run_id)
    if stale or all(key.startswith(_UNVERIFIED) for key in summary):
        # W&B can list a finished run shortly before its final summary.
        raise PublicationDelay("W&B has not published the summary yet")
    expected_state = "failed" if record["status"] == "failed" else "finished"
    if (
        summary.get("record_sha256") != digest(record)
        or remote.state != expected_state
        or remote.job_type != record["task"]
        or remote.group != record["template"]
        or not _matches_summary(record, summary, provider_project)
    ):
        raise PublicationConflict(run_id)
    return record


def _show(client, run, tables):
    """Draw the training curves and attach the importance, fold and task result tables."""

    def table(frame):
        return client.Table(dataframe=frame, allow_mixed_types=True)

    if (history := tables.get("training_history")) is not None:
        run.define_metric("curves/*", step_metric="iteration")
        for row in curves(history):
            run.log(row)
    if (importance := tables.get("feature_importance")) is not None:
        # The chart averages the fits. The table keeps each one.
        mean = importance.groupby("feature", as_index=False)["value"].mean()
        top = mean.sort_values("value", ascending=False).head(_CHART_FEATURES)
        chart = client.plot.bar(table(top), "feature", "value", title="Feature importance")
        run.log({"feature_importance": table(importance), "feature_importance_chart": chart})
    if (folds := tables.get("folds")) is not None:
        run.log({"folds": table(folds)})
    for name in RESULTS:
        if (result := tables.get(name)) is not None:
            run.log({f"results/{name}": table(result)})


class WandbTracker:
    """Use with publish/reconcile. A supplied client implements the SDK surface.

    Set project to keep several library projects in one W&B project.
    """

    takes_details = True

    def __init__(self, *, entity: str | None = None, project: str | None = None, client=None):
        self.project = project
        self.entity = entity or os.environ.get("WANDB_ENTITY")
        self._client = client
        self._open = {}  # Runs started by this process, by run ID.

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
        path = f"{entity}/{self.project or project_name}"
        matches = list(api.runs(path, filters={"name": run_id}))
        if not matches:
            return None
        if len(matches) != 1 or matches[0].id != run_id:
            raise PublicationConflict(run_id)
        return matches[0]

    def lookup(self, project_name: str, run_id: str) -> dict | None:
        if run_id in self._open:
            return None  # The final record is still to be written.
        remote = self._remote(project_name, run_id)
        if remote is None:
            return None
        return verified_record(remote, project_name, run_id, self.project or project_name)

    def _init(self, record: dict, *, resume: str, config: dict):
        template, task = record["template"], record["task"]
        run = self.client.init(
            entity=self.entity,
            project=self.project or record["project_name"],
            group=template,
            job_type=task,
            name=f"{template}-{task}",
            id=record["run_id"],
            resume=resume,
            reinit="create_new",
            tags=[str(record[k]) for k in ("dataset", "leaderboard") if record.get(k)],
            config=config,
            settings=_PRIVATE,
        )
        if run.id != record["run_id"]:
            run.finish(exit_code=1)
            raise PublicationConflict(record["run_id"])
        return run

    def start(self, record: dict, *, settings: dict | None = None) -> None:
        """Show the attempt as running. A later write completes the same W&B run."""
        run_id = record["run_id"]
        summary = _summary(record)
        # Only a final record has a digest. Its absence marks an unfinished run.
        del summary["record_sha256"]
        config = {"started": f"{record['project_name']}/{run_id}"}
        if settings:
            config["settings"] = settings
        run = self._init(record, resume="never", config=config)
        self._open[run_id] = run
        run.summary.update(summary)

    def write(
        self, record: dict, *, settings: dict | None = None, tables: dict | None = None
    ) -> None:
        run_id = record["run_id"]
        summary = _summary(record)
        # As text, because W&B drops empty mappings and the record must come back intact.
        key = "segments" if record["task"] == "segments" else "record"
        config = {key: canonical(record)}
        if settings:
            config["settings"] = settings
        run = self._open.pop(run_id, None)
        if run is None:
            run = self._resume(record, config)
        try:
            # A run opened by start already holds the same settings.
            run.config.update(config, allow_val_change=True)
            if finding := record.get("finding"):
                artifact = self.client.Artifact(run_id, type="finding")
                with artifact.new_file("finding.json", encoding="utf-8") as stream:
                    stream.write(canonical(finding))
                published = run.log_artifact(artifact).wait()
                summary["finding/artifact"] = published.qualified_name
            # Before the summary, whose digest marks the run as complete.
            try:
                _show(self.client, run, tables or {})
            except Exception as exc:  # noqa: BLE001 - details never block the scores
                _log.warning("Run %s is missing some details (%s)", run_id, type(exc).__name__)
            run.summary.update(summary)
        except BaseException:
            run.finish(exit_code=1)
            raise
        run.finish(exit_code=int(record["status"] == "failed"))

    def _resume(self, record, config):
        """Open a new run, or one that an interrupted writer left without a summary."""
        project, run_id = record["project_name"], record["run_id"]
        remote = self._remote(project, run_id)
        if remote is None:
            return self._init(record, resume="never", config=config)
        previous = _record(remote)
        if previous is None:
            same = _started(remote, project, run_id)
        else:
            same = digest(previous) == digest(record)
        if (
            not same
            or remote.state not in ("crashed", "failed")
            or "record_sha256" in dict(remote.summary)
        ):
            raise PublicationConflict(run_id)
        return self._init(record, resume="must", config=config)

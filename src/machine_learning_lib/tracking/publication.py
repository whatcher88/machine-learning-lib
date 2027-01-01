"""One local writer per attempt, including across independent agent processes."""

import fcntl
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol

from ..results import ResultStore
from ..results._tables import digest
from .details import run_settings, run_tables
from .records import experiment_record, publication_record, segments_record, start_record

_log = logging.getLogger(__name__)
# People and agents write these after the runs. They hold text, never scores.
WRITTEN = ("report", "experiment")
# The scores by segment of a run are a record of their own too.
NOT_RUNS = (*WRITTEN, "segments")


class Tracker(Protocol):
    """A missing ID returns None. Unavailable providers must raise instead.

    A tracker can also define start(record) to show an attempt while it runs. A later
    write by the same tracker then completes that provider run.

    With takes_details set, start also receives settings, and write receives settings
    and tables. They are shown next to the record and are not verified.
    """

    def lookup(self, project_name: str, run_id: str) -> dict | None: ...

    def write(self, record: dict) -> None: ...


class PublicationConflict(ValueError):
    """The provider ID already holds incompatible evidence."""


class PublicationDelay(RuntimeError):
    """The provider has the run and does not show its final evidence yet."""


def _path(store: ResultStore, run_id: str) -> Path:
    directory = store.path.with_name(store.path.name + ".tracking")
    return directory / (digest([store.project_name, run_id]) + ".json")


def tracking_state(store: ResultStore, run_id: str) -> dict | None:
    """Last observation, also available after a restart or without a provider."""
    try:
        return json.loads(_path(store, run_id).read_text())
    except FileNotFoundError:
        return None


def pending_publications(store: ResultStore) -> list[dict]:
    """Return unresolved attempts and reviews with the IDs needed for retry."""
    pending = []
    directory = store.path.with_name(store.path.name + ".tracking")
    for path in sorted(directory.glob("*.json")):
        receipt = json.loads(path.read_text())
        if receipt["status"] != "confirmed" and path == _path(store, receipt["run_id"]):
            pending.append(receipt)
    return pending


def _save(path, record, checksum, status, error=None):
    receipt = {
        "run_id": record["run_id"],
        "sha256": checksum,
        "status": status,
        "checked_at": datetime.now(UTC).isoformat(),
        "error": error,
    }
    if "finding_id" in record:
        receipt.update(
            finding_id=record["finding_id"], source_run_id=record["source_run_id"]
        )
    if record["task"] == "segments":
        receipt.update(
            source_run_id=record["source_run_id"], definition=record["definition"]
        )
    if record["task"] == "experiment":
        receipt["experiment_id"] = record["experiment_id"]
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as staged:
        json.dump(receipt, staged)
    Path(staged.name).replace(path)
    return receipt


def _selector(record):
    """The ml publish arguments that send this record again."""
    if record["task"] == "experiment":
        return f"--experiment-id {record['experiment_id']}"
    if "finding_id" in record:
        return f"{record['source_run_id']} --finding-id {record['finding_id']}"
    if record["task"] == "segments":
        # The run and every report of it are sent together.
        return record["source_run_id"]
    return record["run_id"]


def _details(store, tracker, run_id, *, tables):
    """Extra keyword arguments for a tracker that can show more than the record."""
    if not getattr(tracker, "takes_details", False):
        return {}
    try:
        details = {"settings": run_settings(store.get_plan(run_id))}
        if tables:
            details["tables"] = run_tables(store, run_id)
        return details
    except Exception as exc:  # noqa: BLE001 - details never block the scores
        _log.warning("Run %s is sent without its details (%s)", run_id, type(exc).__name__)
        return {}


def _check(store, tracker, record, *, write):
    run_id = record["run_id"]
    checksum = digest(record)
    path = _path(store, run_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Never keep a DuckDB transaction open across a provider call. The lock and
    # receipt use different files so replacing the receipt cannot release the lock.
    with path.with_suffix(".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = tracking_state(store, run_id)
        if previous and previous["sha256"] != checksum:
            return _save(path, record, previous["sha256"], "disputed", "LocalConflict")
        pending = _save(path, record, checksum, "pending")
        try:
            remote = tracker.lookup(store.project_name, run_id)
            if write and remote is None:
                scored = record["task"] not in NOT_RUNS
                details = _details(store, tracker, run_id, tables=True) if scored else {}
                tracker.write(record, **details)
                remote = tracker.lookup(store.project_name, run_id)
            if remote is None:
                return pending
            if digest(remote) != checksum:
                raise PublicationConflict(run_id)
        except PublicationConflict:
            return _save(path, record, checksum, "disputed", "PublicationConflict")
        except Exception as exc:  # noqa: BLE001 - isolate optional provider failures
            # Provider exceptions may contain sensitive connection information.
            if write and not isinstance(exc, PublicationDelay):
                _log.warning(
                    "Saved locally but not sent to tracking (%s). Retry with: ml publish %s",
                    type(exc).__name__,
                    _selector(record),
                )
            return _save(path, record, checksum, "pending", type(exc).__name__)
        return _save(path, record, checksum, "confirmed")


def start(store: ResultStore, tracker: Tracker, run_id: str) -> str | None:
    """Show a reserved attempt as running. A provider failure never blocks the fit."""
    begin = getattr(tracker, "start", None)
    if begin is None:
        return None
    try:
        begin(start_record(store, run_id), **_details(store, tracker, run_id, tables=False))
    except Exception as exc:  # noqa: BLE001 - isolate optional provider failures
        # Provider exceptions may contain sensitive connection information.
        error = type(exc).__name__
        _log.warning("Run %s started without tracking (%s)", run_id, error)
        return error
    return None


def _requested(store, run_id, finding_id, definition):
    """The record of a run, of one of its findings or of one of its reports."""
    if definition is None:
        return publication_record(store, run_id, finding_id=finding_id)
    if finding_id is not None:
        raise ValueError("Give a finding_id or a definition, not both")
    return segments_record(store, run_id, definition)


def publish(
    store: ResultStore,
    tracker: Tracker,
    run_id: str,
    *,
    finding_id: str | None = None,
    definition: str | None = None,
) -> dict:
    """Retry a persisted publication by ID. Only matching readback confirms it."""
    record = _requested(store, run_id, finding_id, definition)
    return _check(store, tracker, record, write=True)


def publish_experiment(store: ResultStore, tracker: Tracker, experiment_id: str) -> dict:
    """Send the conclusion of a closed experiment. Repeating it never writes a second copy."""
    return _check(store, tracker, experiment_record(store, experiment_id), write=True)


def reconcile(
    store: ResultStore,
    tracker: Tracker,
    run_id: str,
    *,
    finding_id: str | None = None,
    definition: str | None = None,
) -> dict:
    """Refresh the local receipt without opening or modifying a provider run."""
    record = _requested(store, run_id, finding_id, definition)
    return _check(store, tracker, record, write=False)

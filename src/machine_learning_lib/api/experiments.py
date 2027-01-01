"""Project-scoped results, standings and reports for Python and the JSON CLI."""

import json
import logging
from dataclasses import asdict

import pandas as pd

from .. import ranking, tracking
from ..backends.planning import board_spec
from ..backends.publication import publish_saved, tracker_for
from ..evaluation import segment_definition
from ..ranking.rules import failed_segment_gates
from ..results import _experiments
from .locations import result_store
from .projects import _project

_log = logging.getLogger(__name__)


def db_status(*, project=None):
    """Describe the local results. With tracking on, also name what was never sent."""
    handle = _project(project)
    store = result_store(handle)
    status = tracking.db_status(store)
    if handle.marker.tracking:
        status["never_sent"] = tracking.never_sent(store)
    return status


def db_schema(*, project=None):
    store = result_store(_project(project))
    if not store.path.is_file():
        return {}
    with store._connection() as db:
        return dict(
            db.execute("""
            SELECT table_name, list(column_name ORDER BY ordinal_position)
            FROM information_schema.columns
            WHERE table_catalog=current_database() AND table_schema='main'
            GROUP BY table_name ORDER BY table_name
        """).fetchall()
        )


def list_experiments(*, project=None, status=None, limit=50):
    return _experiments.summaries(result_store(_project(project)), status=status, limit=limit)


def get_experiment(experiment_id, *, project=None, limit=50):
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("Expected an experiment ID")
    store = result_store(_project(project))
    rows = _experiments.summaries(store, experiment_id=experiment_id)
    if not rows:
        raise KeyError(f"Unknown experiment {experiment_id!r}")
    runs = tracking.list_runs(store, experiment_id=experiment_id, limit=limit)
    return {**rows[0], "runs": runs}


def finish_experiment(
    experiment_id,
    *,
    conclusion,
    project=None,
    best_run_id=None,
    next_experiment=None,
    status="completed",
    tracker=None,
):
    """Close an experiment and, with tracking on, send its conclusion."""
    handle = _project(project)
    store = result_store(handle)
    provider = tracker_for(handle, tracker)
    _experiments.finish(
        store,
        experiment_id,
        status=status,
        conclusion=conclusion,
        best_run_id=best_run_id,
        next_experiment=next_experiment,
    )
    if provider is not None:
        publish_saved(handle, store, provider, experiment_id=experiment_id)
    return get_experiment(experiment_id, project=handle)


def list_runs(*, project=None, **filters):
    return tracking.list_runs(result_store(_project(project)), **filters)


def fold_summary(run_id, *, project=None):
    return tracking.fold_summary(result_store(_project(project)), run_id)


def compare_runs(baseline_run_id, run_id, *, project=None, segments=False):
    store = result_store(_project(project))
    body = tracking.compare_runs(store, baseline_run_id, run_id)
    if segments:
        body["segments"] = {}
        for name in ("baseline", "candidate"):
            row = body[name]
            table = None
            if "segments" in row["artifacts"]:
                frame = store.read_table(row["run_id"], "segments")
                table = json.loads(frame.to_json(orient="records", double_precision=15))
            body["segments"][name] = table
    return body


def _read_entries(blocks, store, ranked) -> list[bool]:
    """Say of each ranked entry what a file with blocks shows of it.

    Return, for each, whether a gate on a segment bars it from the tie.
    """
    run_ids = [row["run_id"] for row in ranked]
    origins = store.entry_origins(run_ids)
    for row in ranked:
        kind, estimator = origins[row["run_id"]]
        row["name"] = row["template"]
        row["kind"] = kind or ("saved forecast" if estimator == "finished_forecast" else "model")
    if blocks.segments:
        try:
            report = store.segment_scores(run_ids, segment_definition(blocks.segments.items()))
        except Exception as exc:  # The ranking is shown without them.
            _log.warning("The scores by segment could not be read: %s", exc)
            report = pd.DataFrame(columns=["run_id", "segment", "metric", "value"])
        _read_segment_scores(blocks, report, ranked)
    return [bool(row.get("failed_segment_gates")) for row in ranked]


def _read_segment_scores(blocks, report, ranked):
    """Say whether each entry is in the report, and which gates on a segment it fails."""
    scored = set(report["run_id"])
    values = {}
    for row in report.itertuples():
        values.setdefault(row.run_id, {})[row.segment, row.metric] = row.value
    for row in ranked:
        known = row["run_id"] in scored
        row["segments"] = "scored" if known else "not scored yet"
        row["failed_segment_gates"] = (
            failed_segment_gates(blocks.gates, values[row["run_id"]]) if known else []
        )


def _read_blocks(blocks, body, ranked):
    """Show a judged ranking by the blocks of its file: the metrics by role and the gates."""
    # Only the gates without a segment are checks, so only they can be among the failed ones.
    gates = {gate.metric: gate for gate in blocks.gates if gate.segment is None}
    for row in ranked:
        row["failed_gates"] = [
            {
                "metric": metric,
                "value": row["metrics"].get(f"test/{metric}"),
                "min": gates[metric].min,
                "max": gates[metric].max,
            }
            for metric in row.pop("failed_checks", [])
        ] + row.pop("failed_segment_gates", [])
    roles = blocks.metrics
    body["metrics"] = [
        {"name": roles.primary, "role": "primary"},
        *({"name": metric, "role": "tie_break"} for metric in roles.tie_break),
        *({"name": metric, "role": "auxiliary"} for metric in roles.auxiliary),
    ]
    shown = [gate.model_dump(exclude_none=True) for gate in blocks.gates]
    rules = {"gates": shown, "tie_within": blocks.tie_within, "notes": blocks.notes}
    body["rules"] = {key: rule for key, rule in rules.items() if rule} or None


def leaderboard(
    name=None,
    *,
    project=None,
    version=None,
    task=None,
    fold_plan=None,
    source="local",
    tracker=None,
):
    """Verify provider copies against local evidence before including remote scores.

    Without a name, read the leaderboard that the folder of the model holds.
    """
    if source not in {"local", "wandb"}:
        raise ValueError("Expected a local or wandb leaderboard")
    handle = _project(project)
    own = handle.board_name()
    name = name or own
    if not name:
        raise ValueError("Name a leaderboard, or add leaderboard.yaml to the folder of the model")
    store = result_store(handle)
    if version is None:
        version = board_spec(handle, name).version
    with store._connection() as db:
        board = ranking.standings(db, name, version, task=task, fold_plan=fold_plan)
        spec = ranking.load_reference(db, name, version).spec
    config = handle.marker.tracking
    receipts = {}
    if source == "wandb" or (config and config.required):
        provider = tracker_for(handle, tracker)
        if source == "wandb" and provider is None:
            raise ValueError("Configure tracking to verify W&B standings")
        # Release the database before doing any provider I/O. Any new arrivals
        # during reconciliation are pending until the next verified read.
        for row in board.entries:
            if row["status"] == "running":
                continue
            key = row["run_id"]
            receipt = (
                tracking.reconcile(store, provider, key)
                if source == "wandb"
                else tracking.tracking_state(store, key)
            )
            receipts[key] = receipt["status"] if receipt else "pending"
        with store._connection() as db:
            board = ranking.standings(
                db, name, version, task=task, fold_plan=fold_plan, confirmations=receipts
            )
    body = asdict(board)
    # The file can change how to read the ranking of its own version. Others keep what was saved.
    rules, blocks = spec, None
    if own == name if own is not None else handle.board_path(name).is_file():
        saved = board_spec(handle, name)
        rules = saved if saved.version == version else spec
        blocks = handle.blocks(name)
    ranked = [row for row in body["entries"] if row["rank"] is not None]
    current = blocks if blocks and blocks.version == version else None
    barred = _read_entries(current, store, ranked) if current else None
    metrics = [row["metrics"] for row in ranked]
    judged = ranking.judge(rules, board.decisions[0][0], metrics, barred=barred)
    for row, answer in zip(ranked, judged, strict=True):
        row.update(answer)
    body.update(
        source=source,
        rules=rules.reading,
        budget=spec.budget.model_dump(),
        last_sync=tracking.db_status(store)["last_sync"],
    )
    if current:
        _read_blocks(current, body, ranked)
    with store._connection() as db:
        groups = {
            run_id: rest
            for run_id, *rest in db.execute(
                "SELECT run_id, experiment_id, experiments.status, hypothesis, conclusion, "
                # A plan can hold every scored key, so only these two parts of it are read.
                "json_extract(runs.plan, '$.entry.models'), "
                "json_extract(runs.plan, '$.entry.join') "
                "FROM runs LEFT JOIN experiments USING (experiment_id) "
                "WHERE run_id IN (SELECT unnest(?))",
                [[e["run_id"] for e in board.entries]],
            ).fetchall()
        }
    for row in body["entries"]:
        *group, models, join = groups[row["run_id"]]
        names = ("experiment_id", "experiment_status", "hypothesis", "conclusion")
        row.update(zip(names, group, strict=True))
        # A saved package, or one saved model, says which models entered and how they join.
        row["models"] = json.loads(models) if models else []
        row["join"] = json.loads(join) if join else None
        row["tracking_status"] = receipts.get(row["run_id"])
        row["findings"] = [
            f["conclusion"] for f in store.findings(row["run_id"]) if f.get("conclusion")
        ]
    return body


def findings(run_id=None, *, project=None, name=None, include_failures=False, version=None):
    handle = _project(project)
    store = result_store(handle)
    if not name and not run_id:
        name = handle.board_name()
    if bool(name) == bool(run_id):
        raise ValueError("Select a leaderboard or one run ID")
    if run_id:
        return tracking.findings(store, run_id)
    entries = leaderboard(name, project=handle, version=version)["entries"]
    return [
        {
            "run_id": e["run_id"],
            "experiment_id": e["experiment_id"],
            "status": e["status"],
            "failure": store.get_run(e["run_id"]).diagnostics.get("failure"),
            "findings": tracking.findings(store, e["run_id"]),
        }
        for e in entries
        if e["status"] == "completed" or (include_failures and e["status"] == "failed")
    ]


def report(run_id, finding, *, project=None, tracker=None):
    handle = _project(project)
    store = result_store(handle)
    recorded = tracking.record_finding(store, run_id, finding)
    provider = tracker_for(handle, tracker)
    if provider is not None:
        publish_saved(handle, store, provider, run_id, finding_id=recorded["finding_id"])
    return recorded


def publish(run_id=None, *, project=None, tracker=None, finding_id=None, experiment_id=None):
    """Repeat a publication by immutable ID without submitting a new fit.

    Select a run, one of its findings, or a closed experiment.
    """
    if bool(run_id) == bool(experiment_id) or (experiment_id and finding_id):
        raise ValueError("Select one run ID, with an optional finding, or one experiment ID")
    handle = _project(project)
    provider = tracker_for(handle, tracker)
    if provider is None:
        raise ValueError("Configure tracking before publishing a run")
    return publish_saved(
        handle,
        result_store(handle),
        provider,
        run_id,
        finding_id=finding_id,
        experiment_id=experiment_id,
    )


def sync(
    *,
    project=None,
    source=None,
    from_project=None,
    profile=None,
    run_id=None,
    template=None,
    task=None,
    tracker=None,
):
    """Import a scoped trusted source or reconcile already local provider records."""
    handle = _project(project)
    store = result_store(handle)
    provider = tracker_for(handle, tracker)
    if profile is not None:
        if source is not None or from_project is not None:
            raise ValueError("Select only one source")
        if bool(run_id) == bool(template) or (run_id and task):
            raise ValueError("Select one run ID or a template with optional task")
        from ..backends.cloud.workflow import source as cloud_source

        source = cloud_source(handle, profile)
    if from_project is not None:
        if source is not None:
            raise ValueError("Select only one source")
        from ..tracking.local_source import LocalSource

        source = LocalSource(result_store(_project(from_project)))
    if source is not None:
        return tracking.sync_runs(
            store, source, run_id=run_id, template=template, task=task, tracker=provider
        )
    if provider is None:
        raise ValueError("Select a trusted source project or configure tracking")
    if bool(run_id) == bool(template) or (run_id and task):
        raise ValueError("Select one run ID or a template with optional task")
    ids = [run_id] if run_id else tracking.local_ids(store, template, task)
    rows = []
    for key in ids:
        row = {
            "run_id": key,
            "tracking": tracking.reconcile(store, provider, key),
            "reports": [
                tracking.reconcile(store, provider, key, finding_id=r["finding_id"])
                for r in store.findings(key)
            ],
        }
        segments = [
            tracking.reconcile(store, provider, key, definition=definition)
            for _, definition in store.segment_reports(key)
        ]
        if segments:
            row["segments"] = segments
        rows.append(row)
    return rows

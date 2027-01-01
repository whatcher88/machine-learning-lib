"""Group runs by leaderboard and experiment, in the order that the library ranks them.

The library decided what is eligible when it saved each run, and that decision is part of
the verified record. This module only puts the eligible scores in order.
"""

from collections import Counter, defaultdict

from ..evaluation import segment_definition
from ..ranking import decision_scores, judge, leaderboard_spec
from ..ranking.board import read_blocks
from ..ranking.rules import by_segment, failed_segment_gates, measured, opened
from ..tracking.publication import NOT_RUNS
from .settings import describe, directions


def _exclusion(run, key, outcomes):
    """Return why a run has no rank, with the reasons that the library already uses."""
    record = run["record"]
    outcome = outcomes.get((record["project_name"], record.get("experiment_id"))) or {}
    if run["state"] != "verified":
        return record["status"] if run["state"] in ("pending", "stopped") else "disputed"
    if record["status"] != "completed":
        return record["status"]
    ranking = record.get("ranking") or {}
    if not ranking.get("eligible"):
        return ranking.get("reason") or "opted_out"
    if outcome.get("status") == "abandoned":
        return "abandoned"
    return None if record["headline"]["comparability_key"] == key else "incompatible"


def _board_key(runs):
    """Scores share a rank order only under one key. The newest ranked run chooses it."""
    ranked = [
        run["record"]
        for run in runs
        if run["state"] == "verified" and (run["record"].get("ranking") or {}).get("eligible")
    ]
    newest = max(ranked, key=lambda r: (r["started_at"], r["run_id"]), default=None)
    return newest["headline"]["comparability_key"] if newest else None


def _rank(eligible, ways):
    """Equal decision scores share a rank, as in the local standings."""
    if not eligible:
        return {}
    first = eligible[0]
    headline = first["record"]["headline"]
    decisions = [(headline["metric"], headline["direction"])]
    for name in (first["settings"].get("trainer") or {}).get("tie_break") or []:
        if name not in ways:
            break  # An unknown direction cannot separate a tie.
        decisions.append((name, ways[name]))
    scores = {
        run["record"]["run_id"]: decision_scores(run["record"]["metrics"], decisions)
        for run in eligible
    }
    return {key: 1 + sum(other < own for other in scores.values()) for key, own in scores.items()}


def _test_rows(runs):
    """Every ranked run scores the same test rows, so one run with folds tells their number."""
    counts = {row.get("test_rows") for run in runs for row in run["folds"]} - {None}
    return counts.pop() if len(counts) == 1 else None


def _labels(runs):
    names = {}
    for run in runs:
        record = run["record"]
        task = record["task"].replace("_", " ")
        names[record["run_id"]] = record["template"] + ("" if task == "train" else f", {task}")
    repeated, seen = Counter(names.values()), Counter()
    for run in runs:  # Oldest first, so a label does not change when a run is added.
        key = run["record"]["run_id"]
        name = names[key]
        seen[name] += 1
        if repeated[name] > 1 and seen[name] > 1:
            names[key] = f"{name} #{seen[name]}"
    return names


def _experiments(runs, outcomes):
    groups = defaultdict(list)
    for run in runs:
        groups[run["record"].get("experiment_id")].append(run["record"])
    rows = []
    for key, records in groups.items():
        hypotheses = [r["hypothesis"] for r in records if r.get("hypothesis")]
        rows.append(
            {
                "id": key,
                "label": next((r["experiment_label"] for r in records if r.get("experiment_label")), None),
                "hypotheses": list(dict.fromkeys(hypotheses)),
                "started_at": min(r["started_at"] for r in records),
                "run_ids": [r["run_id"] for r in records],
                # Written after the runs. None while the experiment is open.
                "outcome": outcomes.get((records[0]["project_name"], key)),
            }
        )
    return sorted(rows, key=lambda row: row["started_at"], reverse=True)


def _is_part(part):
    """Say whether one part of the scores of a report can be read."""
    if not isinstance(part, dict) or not isinstance(part.get("metrics"), dict):
        return False
    if not {"rows", "actual", "predicted"} <= part.keys():
        return False
    numbers = (part["rows"], part["actual"], part["predicted"], *part["metrics"].values())
    return all(value is None or type(value) in (int, float) for value in numbers)


def _has_segments(scores, segments):
    """Say whether the scores of a report have the rows that count and every segment."""
    if not isinstance(scores, dict) or not isinstance(scores.get("segments"), dict):
        return False
    parts = (scores.get("all"), *(scores["segments"].get(name) for name in segments))
    return all(_is_part(part) for part in parts)


def _board_segments(file, ranked, reports, ways):
    """Give each ranked row its scores by segment, as W&B has them.

    file is the parsed leaderboard file. Return the block of the board, and for each ranked
    row whether a gate on a segment bars it from the tie.
    """
    definition = segment_definition(file.segments.items())
    for row in ranked:
        scores = reports.get((row["id"], definition))
        row["segments"], row["failed_segment_gates"] = None, []
        if _has_segments(scores, file.segments):
            row["segments"] = opened(scores, file.names, file.segments)
            values = {
                (segment, metric): value
                for segment, part in row["segments"]["segments"].items()
                for metric, value in part["metrics"].items()
            }
            row["failed_segment_gates"] = failed_segment_gates(file.gates, values)
    tables = {}
    for metric in file.names:
        scored, not_scored = [], []
        for row in ranked:
            if row["segments"] is None:
                not_scored.append({"id": row["id"], "reason": "not scored yet"})
            elif not measured(row["segments"], metric):
                reason = f"the run did not measure {metric}"
                not_scored.append({"id": row["id"], "reason": reason})
            else:
                scored.append(row)
        direction = ways.get(metric)
        cells = by_segment(
            [row["segments"] for row in scored], metric, file.segments, direction, file.tie_within
        )
        entries = [{"id": row["id"], **found} for row, found in zip(scored, cells, strict=True)]
        tables[metric] = {"direction": direction, "entries": entries, "not_scored": not_scored}
    block = {
        "names": [{"name": name, "condition": text} for name, text in file.segments.items()],
        "metrics": list(file.names),
        "gates": [g.model_dump(exclude_none=True) for g in file.gates if g.segment is not None],
        "tables": tables,
    }
    return block, [bool(row["failed_segment_gates"]) for row in ranked]


def _board(identity, runs, rules, outcomes, reports):
    project, name, version, _ = identity
    runs = sorted(runs, key=lambda run: (run["record"]["started_at"], run["record"]["run_id"]))
    ways = {}
    for run in runs:
        ways.update(directions(run["settings"]))
    key = _board_key(runs)
    reasons = {run["record"]["run_id"]: _exclusion(run, key, outcomes) for run in runs}
    eligible = [run for run in runs if reasons[run["record"]["run_id"]] is None]
    ranks, labels = _rank(eligible, ways), _labels(runs)
    rows = []
    for run in runs:
        record = run["record"]
        run_id = record["run_id"]
        rows.append(
            {
                **{k: run[k] for k in ("state", "record", "curves", "importance", "folds", "results", "missing")},
                "id": run_id,
                "label": labels[run_id],
                "rank": ranks.get(run_id),
                "reason": reasons[run_id] if name else "no_leaderboard",
                "settings": describe(run["settings"]),
                "findings": run["findings"],
            }
        )
    # Of two equal scores, the run that finished first goes first.
    rows.sort(
        key=lambda r: (r["rank"] is None, r["rank"] or 0, r["record"].get("finished_at") or "", r["id"])
    )
    headline = eligible[0]["record"]["headline"] if eligible else None
    if headline:
        ways[headline["metric"]] = headline["direction"]
    # The file has the rules of one version. They say nothing about the runs of another.
    current = bool(rules) and rules.get("version") == version
    spec = leaderboard_spec(rules) if current else None
    ranked = [row for row in rows if row["rank"] is not None]
    file = read_blocks(rules) if current else None
    segments, barred = None, None
    if file and file.segments:
        segments, barred = _board_segments(file, ranked, reports, ways)
    if spec and headline:
        metrics = [row["record"]["metrics"] for row in ranked]
        found = judge(spec, headline["metric"], metrics, barred=barred)
        for row, answer in zip(ranked, found, strict=True):
            row.update(answer)
    baselines = [
        run["record"]["run_id"]
        for run in eligible
        if run["record"]["template"] == rules.get("reference") and run["record"]["task"] == "train"
    ]
    board = {
        "name": name,
        "version": version,
        "project": project,
        "problem": next((r["settings"]["problem"] for r in runs if r["settings"].get("problem")), None),
        "metric": headline["metric"] if headline else None,
        "direction": headline["direction"] if headline else None,
        "directions": ways,
        "test_rows": _test_rows(eligible),
        "rules": spec.reading if spec else None,
        "baseline_run_id": baselines[0] if baselines else None,
        "runs": rows,
        "experiments": _experiments(runs, outcomes),
    }
    if segments:
        board["segments"] = segments
    return board


def _attach_findings(runs, findings):
    by_run_id = defaultdict(list)
    for row in findings:
        if row["state"] == "verified":
            by_run_id[row["record"]["source_run_id"]].append(row["record"]["finding"])
    for run in runs:
        own = by_run_id[run["record"]["run_id"]]
        replaced = {finding.get("supersedes") for finding in own}
        run["findings"] = [{**f, "superseded": f["finding_id"] in replaced} for f in own]


def arrange(rows: list[dict], *, rules: dict | None = None) -> list[dict]:
    """Return one ranking per leaderboard version. Rules has the file of each leaderboard."""
    findings = [row for row in rows if row["record"]["task"] == "report"]
    # Only a verified record is sure to name its run and its definition.
    reports = {
        (record.get("source_run_id"), record.get("definition")): record.get("scores")
        for record in (row["record"] for row in rows if row["state"] == "verified")
        if record["task"] == "segments"
    }
    outcomes = {
        (row["record"]["project_name"], row["record"]["experiment_id"]): row["record"]["experiment"]
        for row in rows
        if row["record"]["task"] == "experiment" and row["state"] == "verified"
    }
    runs = [row for row in rows if row["record"]["task"] not in NOT_RUNS]
    _attach_findings(runs, findings)
    groups = defaultdict(list)
    for run in runs:
        record = run["record"]
        name = record.get("leaderboard")
        version = record.get("leaderboard_version") if name else None
        # A leaderboard has one kind of model. Runs without one are kept apart by kind.
        kind = None if name else run["settings"].get("problem")
        groups[record["project_name"], name, version, kind].append(run)
    # Newest version of each leaderboard first. Runs without a leaderboard go last.
    order = sorted(groups, key=lambda k: (k[1] is None, k[1] or "", k[0], -(k[2] or 0), k[3] or ""))
    rules = rules or {}

    def found(key):
        # The file of a model folder wins over a shared file with the same name.
        return rules.get((key[0], key[1])) or rules.get(key[1], {})

    return [_board(key, groups[key], found(key), outcomes, reports) for key in order]

"""Settings and report tables that a tracker shows next to the verified record.

They explain a score and never decide a ranking, so they stay out of the record and its
digest. Predictions, models and file addresses are not part of them.
"""

from ..config._identity import _without_credentials
from ..results import ResultStore
from ..results._tables import canonical

# What each search or diagnostic task found: one row per value, size, trial or feature set.
RESULTS = ("curve", "trials", "selection", "diagnostics", "drift")
TABLES = ("training_history", "feature_importance", "folds", *RESULTS)


def run_settings(plan: dict) -> dict:
    """The choices that can differ between two attempts, without data addresses."""
    pipeline = plan.get("pipeline") or {}
    settings = {
        **pipeline,
        "problem": plan.get("problem"),
        "features": (plan.get("dataset") or {}).get("features"),
        "trainer": plan.get("trainer"),
        "metrics": plan.get("evaluation"),
        # Says if lower or higher is better, also for a project's own metrics.
        "directions": {
            name: rule["direction"]
            for name, rule in (plan.get("metric_definitions") or {}).items()
            if rule.get("direction")
        },
        "task": (plan.get("options") or {}).get("parameters"),
    }
    used = {k: v for k, v in settings.items() if v not in (None, [], {})}
    return _without_credentials(used)


def run_tables(store: ResultStore, run_id: str) -> dict:
    """The saved report tables of a finished attempt, by name."""
    saved = store.table_descriptors(run_id)
    tables = {name: store.read_table(run_id, name) for name in TABLES if name in saved}
    if "selection" in tables:  # A table cell holds text or a number, not a list.
        names = tables["selection"]["features"].map(lambda row: canonical(list(row)))
        tables["selection"] = tables["selection"].assign(features=names)
    return tables


def curves(history) -> list[dict]:
    """One row per iteration, with one column per split, metric and fit."""
    several = len(history[["point_id", "fold"]].drop_duplicates()) > 1
    rows = {}
    for row in history.to_dict("records"):
        fit = f"{row['point_id']}/fold-{row['fold']}/" if several else ""
        step = rows.setdefault(row["step"], {"iteration": row["step"]})
        step[f"curves/{fit}{row['split']}/{row['metric']}"] = row["value"]
    return [rows[step] for step in sorted(rows)]

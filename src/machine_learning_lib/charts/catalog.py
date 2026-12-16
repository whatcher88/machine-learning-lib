"""Chart availability from saved evidence. Discovery never imports Plotly."""

from functools import cached_property

CANDIDATES = {
    "learning_curve": ("learning_curves", "curve", "fraction"),
    "time_learning_curve": ("time_learning_curves", "curve", "window_days"),
    "validation_curve": ("validation_curves", "curve", "value"),
    "feature_selection": ("feature_selection", "selection", "n_features"),
    "tuning_history": ("tune", "trials", "trial"),
}
DEFAULTS = {task: name for name, (task, _, _) in CANDIDATES.items()} | {
    "adversarial_validation": "feature_drift",
    "cross_validation": "cross_validation",
    "evaluate": "segments",
}
REQUIRED = {
    "cross_validation": ("folds", {"fold", "point_id"}),
    "feature_drift": ("drift", {"method", "feature", "distance"}),
    "training_history": ("training_history", {"metric", "step", "value", "split"}),
    "feature_importance": ("feature_importance", {"feature", "value", "rank"}),
    "segments": ("segments", {"dimension", "is_reference", "label", "value", "metric"}),
}


class Unavailable(ValueError):
    """The requested chart lacks a required saved output."""


class Evidence:
    """Only read requested, checksummed tables. Never expose index levels or dataset keys."""

    def __init__(self, store, run_id):
        self.run = store.get_run(run_id)
        if self.run.status != "completed":
            raise Unavailable(
                f"Run {run_id} is {self.run.status}. Choose a completed run"
            )
        self.plan = store.get_plan(run_id)
        self.descriptors = store.table_descriptors(run_id)
        self.keys = set(self.plan.get("dataset", {}).get("key", ()))
        self.warnings = []
        self._frames = {}

    @cached_property
    def objective(self):
        if self.run.headline:
            return self.run.headline.metric
        return self.plan.get("trainer", {}).get("optimize")

    def direction(self, metric):
        if not metric:
            return None
        if metric == self.objective:
            if self.run.headline:
                return self.run.headline.direction
            return self.plan.get("trainer", {}).get("direction")
        return self.plan.get("metric_definitions", {}).get(metric, {}).get("direction")

    def columns(self, table):
        desc = self.descriptors.get(table, {})
        return (
            [k for k in desc.get("columns", []) if k not in self.keys]
            if desc.get("row_count")
            else []
        )

    def table(self, table):
        if table not in self._frames:
            columns = self.columns(table)
            if not columns:
                raise Unavailable(
                    f"No chartable table {table!r}. Available: {list(self.descriptors)}"
                )
            frame = self.run.table(table).reset_index(drop=True)
            if self.keys.intersection(frame):
                self.warnings.append(f"Excluded dataset key columns in {table}")
            if table in ("segments", "fold_segments"):
                hidden = frame.dimension.isin(self.keys)
                if hidden.any():
                    self.warnings.append(f"Excluded key dimensions in {table}")
                    frame = frame.loc[~hidden]
            self._frames[table] = frame[columns].reset_index(drop=True)
        return self._frames[table]

    def _sources(self, name):
        if name in CANDIDATES:
            task, table, x = CANDIDATES[name]
            if self.run.task != task:
                raise Unavailable(f"{name} requires a {task} run")
            required = {"point_id", "selected", x}
            if not {"point_id", "fold", "train_rows"}.issubset(self.columns("folds")):
                raise Unavailable(f"{name} requires saved folds")
            tables = [table, "folds"]
        elif name in REQUIRED:
            table, required = REQUIRED[name]
            tables = [table]
            if name == "feature_drift":
                if "validation/roc_auc" not in self.columns("diagnostics"):
                    raise Unavailable("feature_drift requires origin diagnostics")
                tables.append("diagnostics")
        else:
            raise Unavailable(
                f"Unknown chart {name!r}. Use --list to see available charts"
            )
        if not required.issubset(self.columns(table)):
            raise Unavailable(f"{name} requires saved {table} with {sorted(required)}")
        return tables

    def describe(self, name):
        tables = self._sources(name)
        primary = tables[0]
        options = ["title", "subtitle", "caption", "color", "facet_col", "facet_row"]
        info = {"tables": tables, "options": options}
        if name in CANDIDATES or name == "cross_validation":
            info["metrics"] = [
                c.split("/", 1)[1]
                for c in self.columns(primary)
                if isinstance(c, str) and c.startswith("validation/")
            ]
        if name in (
            "segments",
            "training_history",
            "feature_importance",
            "cross_validation",
        ):
            frame = self.table(primary)
            if name == "segments":
                frame = frame.loc[~frame.is_reference]
                info["dimensions"] = frame.dimension.dropna().unique().tolist()
                if not info["dimensions"]:
                    raise Unavailable(
                        "segments requires saved non-key groups beyond the overall reference"
                    )
                options.append("dimension")
            if name in ("segments", "training_history"):
                info["metrics"] = (
                    frame.loc[frame.value.notna(), "metric"].unique().tolist()
                )
            if "point_id" in frame and name != "segments":
                info["points"] = frame.point_id.dropna().unique().tolist()
                options.append("point")
        if "metrics" in info:
            if not info["metrics"]:
                raise Unavailable(f"No measured scores in {primary}")
            options.append("metric")
        return info

    def default(self):
        if self.run.task == "train":
            for name in ("training_history", "feature_importance", "segments"):
                try:
                    self.describe(name)
                except Unavailable:
                    continue
                return name
        return DEFAULTS.get(self.run.task)

    def listing(self):
        available, unavailable = {}, {}
        for name in (*CANDIDATES, *REQUIRED):
            try:
                available[name] = self.describe(name)
            except Unavailable as exc:
                unavailable[name] = str(exc)
        default = self.default()
        return {
            "run_id": self.run.run_id,
            "task": self.run.task,
            "metrics": dict(self.run.metrics),
            "default": default if default in available else None,
            "charts": available,
            "unavailable": unavailable,
            "tables": {
                name: self.columns(name)
                for name in self.descriptors
                if self.columns(name)
            },
            "reason": None if available else "no_chart_data",
            "warnings": self.warnings,
        }

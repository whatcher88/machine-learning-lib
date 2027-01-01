"""Flatten a run's settings into short rows that two runs can be compared by."""

from collections.abc import Mapping

from ..evaluation import metric_definitions
from ..registry import Registry
from ..registry.catalog import GIVE_WAY
from ..types import ComponentSpec

# Only the built-in networks read these trainer fields. A booster has its own learning
# rate, so the trainer's default next to it would be misleading.
_NETWORK = {"batch_size", "learning_rate", "loss", "max_epochs", "optimizer", "shuffle"}
_BUILTIN = "machine_learning_lib.pipeline.estimators."


def _component(item) -> str:
    values = ", ".join(f"{k}={v}" for k, v in (item.get("parameters") or {}).items())
    return f"{item['name']}({values})" if values else item["name"]


def _is_component(value):
    return isinstance(value, Mapping) and "name" in value


def _flat(value, prefix=""):
    if isinstance(value, Mapping) and value and not _is_component(value):
        for key, item in value.items():
            yield from _flat(item, f"{prefix}.{key}" if prefix else key)
    elif value not in (None, [], {}):
        yield prefix, _component(value) if _is_component(value) else value


def _ignored(settings) -> set[str]:
    trainer = settings.get("trainer") or {}
    name = (settings.get("estimator") or {}).get("name")
    paths = {e.name: e.path for e in Registry().components("estimator")}
    path = paths.get(name, "")
    ours = path.startswith(_BUILTIN) and ".torch." not in path
    return _NETWORK if ours and not trainer.get("name") else set()


def describe(settings: dict) -> list[dict]:
    """Return rows of group, name and value. Unused ones carry used=False."""
    rows = []

    def add(group, name, value, used=True):
        rows.append({"group": group, "name": name, "value": value, "used": used})

    rest = {k: v for k, v in settings.items() if k != "directions"}
    if estimator := rest.pop("estimator", None):
        add("Model", "estimator", estimator["name"])
        for name, value in _flat(estimator.get("parameters") or {}):
            add("Model", name, value)
    if features := rest.pop("features", None):
        add("Features", "features", features)
    for index, item in enumerate(rest.pop("preprocessors", None) or [], 1):
        name = f"step {index}"
        if "steps" in item:
            add("Preprocessing", f"{name} columns", item.get("columns") or [])
            add("Preprocessing", name, [_component(step) for step in item["steps"]])
        else:
            add("Preprocessing", name, _component(item))
    ignored = _ignored(settings)
    for name, value in _flat(rest.pop("trainer", None) or {}):
        add("Training", name, value, used=name not in ignored)
    for name, value in _flat(rest.pop("task", None) or {}):
        add("Task", name, value)
    for name, value in rest.items():
        if isinstance(value, list):
            value = [_component(v) if _is_component(v) else v for v in value]
        for path, item in _flat(value, name):
            add("Scoring", path, item)
    return rows


def directions(settings: dict) -> dict[str, str | None]:
    """Return min or max for each metric, and None for one that is only shown.

    Runs sent by an older version do not say it, so there only built-in metrics are known.
    """
    result, registry = {}, Registry()
    saved = settings.get("directions") or {}
    for item in settings.get("metrics") or []:
        # In a run that old, these names could only be metrics of the project.
        if not saved and isinstance(item, dict) and item.get("name") in GIVE_WAY:
            continue
        try:
            spec = ComponentSpec(item["name"], item.get("parameters") or {})
            found = metric_definitions((spec,), registry)
        except (ValueError, KeyError, TypeError):
            continue
        result.update({name: rule["direction"] for name, rule in found.items()})
    return {**result, **saved}

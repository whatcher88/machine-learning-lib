"""Versioned metric identities and operating policies."""

from ..registry import Registry
from ..types import ComponentSpec
from ._operating_point import POLICY
from .metrics import recall_at_1pct_fpr


def metric_definitions(metrics: tuple[ComponentSpec, ...], registry: Registry) -> dict:
    """Describe scoring policy independently of optional diagnostic segment definitions."""
    definitions = {}
    for item in metrics:
        entry = registry.lookup("evaluation", item.name)
        if entry.kind == "metric":
            inputs = [entry.options["input"]]
            outputs = {entry.name: entry.options["direction"]}
        else:
            inputs, outputs = sorted(entry.symbol.requires), entry.symbol.produces
        for name, direction in outputs.items():
            if name in definitions:
                raise ValueError(f"Duplicate evaluation output from {item.name}")
            definitions[name] = {
                "component": entry.name,
                "inputs": inputs,
                "direction": direction,
                "unit": entry.options.get("unit"),
                "version": 1,
            }
            if entry.symbol is recall_at_1pct_fpr:
                definitions[name].update(POLICY)
    return definitions

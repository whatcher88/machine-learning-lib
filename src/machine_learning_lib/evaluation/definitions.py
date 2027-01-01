"""Bind scalar functions and business evaluators for both Python and project scoring."""

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial

from .. import register
from ..contracts import Evaluator
from ..registry import Registry
from ..types import ComponentSpec, Direction
from ._operating_point import POLICY
from .metrics import recall_at_1pct_fpr


@dataclass(frozen=True)
class Metric:
    """A local scalar on a named prediction field. No registration is required."""

    name: str
    function: Callable[..., float]
    input: str
    direction: Direction | None  # None is only shown: it has no better side.
    unit: str | None = None

    def __post_init__(self):
        if not self.name or not self.input or not callable(self.function):
            raise ValueError("A metric requires a name, a function and an input field")
        if self.direction not in ("min", "max", None):
            raise ValueError("Expected metric direction min or max")

    @classmethod
    def from_function(cls, function: Callable[..., float]) -> "Metric":
        declaration = getattr(function, "__ml_declaration__", None)
        if not isinstance(declaration, register.Declaration) or declaration.kind != "metric":
            raise TypeError(
                "Wrap a local scalar function in Metric(name, function, input, direction)"
            )
        options = declaration.options
        return cls(
            declaration.name, function, options["input"], options.get("direction"), options.get("unit")
        )


@dataclass(frozen=True)
class _Business:
    name: str
    requires: set[str]
    produces: dict[str, Direction | None]
    create: Callable[[], Evaluator]


MetricObject = Metric | Evaluator | Callable[..., float]


def bind(item: ComponentSpec | MetricObject, registry: Registry) -> Metric | _Business:
    """Keep one fresh business evaluator per population, including segment subsets."""
    if isinstance(item, ComponentSpec):
        entry = registry.lookup("evaluation", item.name)
        if entry.kind == "metric":
            return Metric.from_function(entry.create(**item.parameters))
        contract = entry.contract(item.parameters)
        return _Business(
            entry.name,
            contract.requires,
            contract.produces,
            lambda: entry.create(**item.parameters),
        )
    if isinstance(item, Evaluator):
        return _Business(type(item).__name__, item.requires, item.produces, partial(deepcopy, item))
    return item if isinstance(item, Metric) else Metric.from_function(item)


def definitions_for(metrics: Iterable[Metric | _Business]) -> dict:
    definitions = {}
    for item in metrics:
        scalar = isinstance(item, Metric)
        inputs = [item.input] if scalar else sorted(item.requires)
        outputs = {item.name: item.direction} if scalar else item.produces
        for name, direction in outputs.items():
            if name in definitions:
                raise ValueError(f"Duplicate evaluation output from {item.name}")
            definitions[name] = {
                "component": item.name,
                "inputs": inputs,
                "direction": direction,
                "unit": item.unit if scalar else None,
                "version": 1,
            }
            if scalar and item.function is recall_at_1pct_fpr:
                definitions[name].update(POLICY)
    return definitions


def metric_definitions(metrics: tuple[ComponentSpec, ...], registry: Registry) -> dict:
    """Describe scoring policy independently of optional diagnostic segment definitions."""
    return definitions_for(bind(item, registry) for item in metrics)

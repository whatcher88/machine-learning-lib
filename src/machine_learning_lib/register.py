"""Declarations live on their authoring symbols, never in a global catalog."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class Declaration:
    kind: str
    name: str
    options: Mapping[str, str]


def declaration(component: object) -> Declaration | None:
    """Look only at this symbol, excluding declarations on base classes."""
    return vars(component).get("__ml_declaration__")


def _kind(kind: str):
    def register(name: str, **options: str) -> Callable[[T], T]:
        def decorate(component: T) -> T:
            setattr(component, "__ml_declaration__", Declaration(kind, name, MappingProxyType(options)))
            return component

        return decorate

    return register


source = _kind("source")
processor = _kind("processor")
splitter = _kind("splitter")
sampler = _kind("sampler")
preprocessor = _kind("preprocessor")
estimator = _kind("estimator")
calibrator = _kind("calibrator")
postprocessor = _kind("postprocessor")
metric = _kind("metric")
evaluator = _kind("evaluator")
trainer = _kind("trainer")
task = _kind("task")

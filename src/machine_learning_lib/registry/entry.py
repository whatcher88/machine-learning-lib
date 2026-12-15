"""Metadata and construction for a single registered component."""

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .. import register
from ..types import Capabilities
from ._validation import RegistryError, parameters, qualified


@dataclass(frozen=True)
class Entry:
    """A project export or a built-in name handled by the execution layer."""

    kind: str
    name: str
    symbol: Callable | None = None
    capabilities: Capabilities | None = None
    builtin: bool = False

    @property
    def path(self) -> str:
        if self.symbol is None:
            return f"built-in {self.kind}.{self.name}"
        return qualified(self.symbol)

    @property
    def options(self) -> Mapping[str, str]:
        if self.symbol is None:
            return {}
        return register.declaration(self.symbol).options

    def validate(self, values: Mapping[str, object], *, sample_weight: bool = False) -> dict:
        if sample_weight and not (self.capabilities and self.capabilities.sample_weight):
            raise RegistryError(f"{self.path} does not support sample weights")
        return parameters(self.symbol, values)

    def create(self, **values):
        if self.symbol is None:
            raise RegistryError(f"{self.path} belongs to the execution adapter")
        validated = self.validate(values)
        return self.symbol(**validated) if inspect.isclass(self.symbol) else self.symbol

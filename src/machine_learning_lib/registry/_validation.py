"""Validate exports without constructing a model or importing optional backends."""

import inspect
import re
from collections.abc import Callable, Mapping
from typing import get_type_hints

from pydantic import TypeAdapter, ValidationError

from .. import register
from ..contracts import (
    Calibrator,
    Estimator,
    Evaluator,
    Postprocessor,
    Preprocessor,
    Task,
)
from ..contracts.tasks import trainer_batches
from ..types import Capabilities


class RegistryError(ValueError):
    """The project cannot supply the requested component."""


class ParameterError(RegistryError):
    def __init__(self, name: str, message: str):
        self.name = name
        super().__init__(f"{name}: {message}")


def qualified(symbol: Callable) -> str:
    return f"{symbol.__module__}.{symbol.__qualname__}"


def _bind(function, *args, **kwargs) -> None:
    try:
        inspect.signature(function).bind(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"incompatible signature for {qualified(function)}: {exc}") from exc


def _fields(value) -> bool:
    return isinstance(value, (set, frozenset)) and all(isinstance(s, str) and s for s in value)


_BASES = {
    "estimator": Estimator,
    "evaluator": Evaluator,
    "postprocessor": Postprocessor,
    "preprocessor": Preprocessor,
    "calibrator": Calibrator,
    "task": Task,
}
# For extension points without a shared ABC, check the documented call shape.
_METHODS = {
    "source": {"read": 1},
    "processor": {"process": 1},
    "splitter": {"split": 2},
    "sampler": {"sample": 2},
    "preprocessor": {"fit": 2, "transform": 1},
    "calibrator": {"fit": 2, "transform": 1},
    "postprocessor": {"transform": 2},
    "evaluator": {"evaluate": 2},
    "estimator": {"fit": 1, "predict": 1, "save": 1, "load": 1},
    "trainer": {"fit": 2},
    "task": {"run": 1},
}


def check_export(symbol: Callable, declaration: register.Declaration) -> None:
    kind, name, options = declaration.kind, declaration.name, declaration.options
    path = qualified(symbol)
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise RegistryError(f"{path}: expected a short component name, got {name!r}")
    allowed = {"dependency"}
    if kind == "estimator":
        allowed.add("family")
        if "family" in options and (
            not isinstance(options["family"], str) or not re.fullmatch(r"[\w-]+", options["family"])
        ):
            raise RegistryError(f"{path}: expected a short estimator family name")
    if kind == "metric":
        allowed.update({"input", "direction", "unit"})
    if set(options) - allowed or not all(isinstance(v, str) and v for v in options.values()):
        raise RegistryError(f"{path}: invalid options {options!r}, expected {sorted(allowed)}")

    if kind == "metric":
        if (
            not inspect.isfunction(symbol)
            or not options.get("input")
            or options.get("direction") not in ("min", "max")
        ):
            raise RegistryError(
                f"{path}: expected a metric function with input and direction (min or max)"
            )
        _bind(symbol, None, None)
        return
    if kind in ("source", "processor") and inspect.isfunction(symbol):
        _bind(symbol, None)
        return

    base = _BASES.get(kind, object)
    if not inspect.isclass(symbol) or not issubclass(symbol, base) or inspect.isabstract(symbol):
        raise RegistryError(f"{path}: expected a concrete {base.__name__} class for {kind}")
    if kind == "trainer":
        _bind(symbol, None, registry=None, diagnostics=frozenset())
    for method, count in _METHODS[kind].items():
        func = getattr(symbol, method, None)
        if not callable(func):
            raise RegistryError(f"{path}: missing {method} for {kind}")
        extra = {}
        if kind == "estimator" and method == "fit":
            extra = {"context": None}
        if kind == "trainer":
            extra = trainer_batches(func, stopping=None, calibration=None, correction=None)
        if inspect.isfunction(func) and not isinstance(
            inspect.getattr_static(symbol, method), staticmethod
        ):
            count += 1  # unbound self
        if method == "load" and not inspect.ismethod(func):
            raise RegistryError(f"{path}: load must be a classmethod")
        _bind(func, *([None] * count), **extra)

    if kind == "estimator":
        caps = getattr(symbol, "capabilities", None)
        if (
            not isinstance(caps, Capabilities)
            or not caps.problems
            or not _fields(caps.problems)
            or not caps.prediction_fields
            or not _fields(caps.prediction_fields)
            or type(caps.sample_weight) is not bool
        ):
            raise RegistryError(
                f"{path}: expected Capabilities declaring problems and prediction fields"
            )
    if kind in ("postprocessor", "evaluator"):
        if not _fields(getattr(symbol, "requires", None)):
            raise RegistryError(f"{path}: requires must declare a set of fields")
        outputs = getattr(symbol, "produces", None)
        if kind == "postprocessor":
            if not outputs or not _fields(outputs):
                raise RegistryError(f"{path}: produces must declare prediction fields")
        elif (
            not isinstance(outputs, dict)
            or not outputs
            or not all(isinstance(k, str) and k and v in ("min", "max") for k, v in outputs.items())
        ):
            raise RegistryError(f"{path}: produces must map score names to directions (min or max)")


def parameters(constructor: Callable | None, values: Mapping[str, object]) -> dict:
    if not inspect.isclass(constructor):
        if values:
            raise RegistryError(f"no constructor parameters expected, got {sorted(values)}")
        return {}
    signature = inspect.signature(constructor)
    for name in values:
        if name not in signature.parameters:
            raise ParameterError(
                name, f"unknown parameter, expected one of {list(signature.parameters)}"
            )
    _bind(constructor, **values)
    if not values:
        return {}
    hints = get_type_hints(constructor.__init__, include_extras=True)
    result = {}
    for name, value in values.items():
        if name not in hints:
            raise ParameterError(name, "expected a declared parameter type")
        try:
            result[name] = TypeAdapter(hints[name]).validate_python(value, strict=True)
        except ValidationError as exc:
            raise ParameterError(name, exc.errors()[0]["msg"]) from None
    return result

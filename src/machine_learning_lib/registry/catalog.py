"""Discover and resolve component exports for one project."""

import inspect
from importlib import import_module
from importlib.util import find_spec
from pkgutil import iter_modules

from .. import register
from ._validation import RegistryError, check_export, qualified
from .entry import Entry

_KINDS = (
    "source",
    "splitter",
    "sampler",
    "preprocessor",
    "estimator",
    "calibrator",
    "postprocessor",
    "metric",
    "evaluator",
    "trainer",
    "task",
)


_BUILTINS = (
    *(Entry("source", name, builtin=True) for name in ("parquet", "frame", "duckdb")),
    *(
        Entry("splitter", name, builtin=True)
        for name in (
            "time_based",
            "random",
            "stratified",
            "grouped",
            "preassigned",
        )
    ),
    Entry("task", "train", builtin=True),
    Entry("task", "cross_validation", builtin=True),
    Entry("task", "evaluate", builtin=True),
)

# A family exports its own public adapters. Keep framework imports inside adapter methods.
_MODULES = {
    "task": ("tasks.experiments",),
    "calibrator": ("pipeline.calibrators",),
    "postprocessor": ("pipeline.postprocessors",),
    "preprocessor": ("pipeline.preprocessors",),
    "metric": ("evaluation.metrics",),
    "evaluator": ("evaluation.evaluators",),
    "sampler": ("training.samplers",),
}

# Built-in metrics that came after projects could have a metric or evaluator of the same name.
# The one of the project keeps the name. Every other clash is an error.
GIVE_WAY = ("bias", "wape")


class Registry:
    """Look up declared names within one importable consumer package."""

    def __init__(self, package: str | None = None):
        self.package = package
        self._catalog: dict[str, dict[str, Entry]] = {}
        self._families: dict[str, dict[str, str]] = {}

    def _exports(self, kind: str):
        if kind == "estimator":
            from ..pipeline import estimators

            for family in iter_modules(estimators.__path__):
                if family.ispkg and not family.name.startswith("_"):
                    module = import_module(f"{estimators.__name__}.{family.name}")
                    yield from self._collect(module, kind, True)
        for path in _MODULES.get(kind, ()):
            yield from self._collect(import_module(f"machine_learning_lib.{path}"), kind, True)
        if not self.package:
            return
        category = f"{self.package}.{kind}s"
        try:
            module = import_module(category)
        except ModuleNotFoundError as exc:
            if exc.name == category and find_spec(category) is None:
                return
            exc.add_note(f"Importing category {category}")
            raise
        except ImportError as exc:
            exc.add_note(f"Importing category {category}")
            raise

        yield from self._collect(module, kind, False)

    @staticmethod
    def _collect(module, kind: str, builtin: bool):
        category = module.__name__
        for binding, symbol in vars(module).items():
            if binding.startswith("_") or not (
                inspect.isclass(symbol) or inspect.isfunction(symbol)
            ):
                continue
            declaration = register.declaration(symbol)
            if declaration is None:
                continue
            if declaration.kind != kind:
                raise RegistryError(
                    f"{category}.{binding}: {qualified(symbol)} is a {declaration.kind}, expected {kind}"
                )
            check_export(symbol, declaration)
            caps = symbol.capabilities if kind == "estimator" else None
            yield Entry(kind, declaration.name, symbol, caps, builtin)

    def _load(self, kind: str) -> None:
        if kind in self._catalog:
            return
        if kind not in _KINDS:
            raise RegistryError(f"unknown kind {kind!r}, expected one of {_KINDS}")
        group = ("metric", "evaluator") if kind in ("metric", "evaluator") else (kind,)
        # Only publish after the whole lookup namespace has passed validation.
        entries = {b.name: b for b in _BUILTINS if b.kind in group}
        for category in group:
            for item in self._exports(category):
                previous = entries.get(item.name)
                if item.name in GIVE_WAY and previous and previous.builtin and not item.builtin:
                    previous = None
                if previous and previous.symbol is not item.symbol:
                    origin = f"built-in {previous.name} " if previous.builtin else ""
                    raise RegistryError(
                        f"duplicate alias {item.name!r}: {origin}{previous.path} and {item.path}"
                    )
                entries[item.name] = item
        if kind == "estimator":
            self._families = _estimator_families(entries)
        for category in group:
            self._catalog[category] = {k: e for k, e in entries.items() if e.kind == category}

    def estimator_name(self, name: str, problem: str | None) -> str:
        """Resolve a short family name without importing its optional dependency."""
        self._load("estimator")
        variants = self._families.get(name)
        if variants is None:
            return name
        if problem is None:
            raise RegistryError(f"Specify the problem for a multi-problem estimator: {name}")
        if problem not in variants:
            raise RegistryError(f"Estimator family {name!r} does not support problem {problem!r}")
        return variants[problem]

    def components(self, kind: str | None = None) -> tuple[Entry, ...]:
        """List available names without checking optional runtime dependencies."""
        result = []
        for category in (kind,) if kind else _KINDS:
            self._load(category)
            result.extend(self._catalog[category].values())
        return tuple(result)

    def lookup(self, kind: str, name: str, *, problem: str | None = None) -> Entry:
        if kind == "estimator":
            name = self.estimator_name(name, problem)
        kinds = ("metric", "evaluator") if kind == "evaluation" else (kind,)
        choices = {}
        for category in kinds:
            self._load(category)
            choices.update(self._catalog[category])
        if name not in choices:
            hint = ""
            if self.package:
                paths = " or ".join(
                    f"{self.package.replace('.', '/')}/{k}s/__init__.py" for k in kinds
                )
                hint = f". Export a decorated symbol in {paths}"
            raise RegistryError(f"unknown {kind} {name!r}, available: {sorted(choices)}{hint}")
        entry = choices[name]
        dependency = entry.options.get("dependency")
        if dependency:
            try:
                spec = find_spec(dependency)
            except ModuleNotFoundError:
                spec = None
            if spec is None:
                raise RegistryError(f"{entry.path} requires missing dependency {dependency!r}")
        return entry


def _estimator_families(entries: dict[str, Entry]) -> dict[str, dict[str, str]]:
    families = {}
    for entry in entries.values():
        family = entry.options.get("family")
        if not family:
            continue
        if family in entries:
            raise RegistryError(
                f"Estimator family {family!r} conflicts with {entries[family].path}"
            )
        variants = families.setdefault(family, {})
        for problem in sorted(entry.capabilities.problems):
            if problem in variants:
                raise RegistryError(
                    f"Ambiguous estimator family {family!r} for {problem}: "
                    f"{variants[problem]} and {entry.name}"
                )
            variants[problem] = entry.name
    return families

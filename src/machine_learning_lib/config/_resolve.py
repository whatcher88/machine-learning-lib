"""Check the selected interfaces, then construct the shared request records."""

from dataclasses import dataclass, field
from pathlib import Path

from ..registry import Entry, ParameterError, Registry, RegistryError
from ..types import ComponentSpec, DatasetSpec, PipelineSpec, TaskOptions, TrainerSpec
from ._schema import Component, Dataset, Options, Template
from ._yaml import Document


def dataset_spec(root: Path, data: Dataset) -> DatasetSpec:
    return DatasetSpec(
        source=data.source.name,
        uri=(root / data.source.uri).resolve(),
        key=tuple(data.key),
        features=tuple(data.features),
        context=tuple(data.context or ()),
        label_condition=data.label.condition,
        horizon_days=data.label.horizon_days,
        train_period=data.train_period,
        test_period=data.test_period,
        split_method=data.split.method,
        time_col=data.split.time_col,
        validation_start=data.split.validation_start,
        filters=tuple(data.filters or ()),
    )


@dataclass
class Selection:
    document: Document
    registry: Registry
    entries: dict[str, Entry] = field(default_factory=dict)

    def select(self, key: str, kind: str, name: str) -> Entry:
        try:
            entry = self.registry.lookup(kind, name)
        except RegistryError as exc:
            raise self.document.error(key, name, str(exc)) from exc
        self.entries[key] = entry
        return entry

    def component(self, key: str, kind: str, item: Component) -> tuple[Entry, ComponentSpec]:
        entry = self.select(key + ".name", kind, item.name)
        try:
            params = entry.validate(item.parameters)
        except ParameterError as exc:
            field_path = f"{key}.parameters.{exc.name}"
            raise self.document.error(field_path, item.parameters[exc.name], str(exc)) from exc
        except RegistryError as exc:
            raise self.document.error(key + ".parameters", item.parameters, str(exc)) from exc
        return entry, ComponentSpec(item.name, params)

    def options(self, task: str) -> TaskOptions:
        self.select("task", "task", task)
        options = self.document.validate(Options, key=f"tasks.{task}")
        return TaskOptions(score_on=options.score_on, outputs=options.outputs)

    def pipeline(self, template: Template) -> tuple[PipelineSpec, set[str]]:
        entry, estimator = self.component("pipeline.estimator", "estimator", template.pipeline.estimator)
        caps = entry.capabilities
        if template.problem not in caps.problems:
            raise self.document.error(
                "problem", template.problem, f"{entry.path} supports {sorted(caps.problems)}"
            )

        available = set(caps.prediction_fields)
        steps = []
        for index, step in enumerate(template.pipeline.postprocessors or ()):
            key = f"pipeline.postprocessors.{index}"
            entry, spec = self.component(key, "postprocessor", step)
            self._require(key, entry, entry.symbol.requires, available)
            available.update(entry.symbol.produces)
            steps.append(spec)
        return PipelineSpec(estimator, tuple(steps)), available

    def _require(self, key: str, entry: Entry, required: set[str], available: set[str]):
        missing = required - available
        if missing:
            raise self.document.error(
                key + ".name",
                entry.name,
                f"requires {sorted(missing)}, available fields: {sorted(available)}",
            )

    def scores(
        self, template: Template, fields: set[str]
    ) -> tuple[tuple[ComponentSpec, ...], TrainerSpec]:
        available = fields | {f"context.{c}" for c in template.dataset.context or ()}
        directions = {}
        metrics = []
        for index, metric in enumerate(template.evaluation.metrics):
            key = f"evaluation.metrics.{index}"
            entry, spec = self.component(key, "evaluation", metric)
            if entry.kind == "metric":
                required = {entry.options["input"]}
                produced = {entry.name: entry.options["direction"]}
            else:
                required, produced = entry.symbol.requires, entry.symbol.produces
            self._require(key, entry, required, available)
            if metric.input is not None and metric.input not in required:
                raise self.document.error(key + ".input", metric.input, f"expected {sorted(required)}")
            if metric.direction and set(produced.values()) != {metric.direction}:
                raise self.document.error(
                    key + ".direction", metric.direction, f"declared directions: {produced}"
                )
            for score, direction in produced.items():
                if score in directions:
                    raise self.document.error(key + ".name", entry.name, f"duplicate score {score!r}")
                directions[score] = direction
            metrics.append(spec)

        strategy = template.trainer.strategy
        if strategy.optimize not in directions:
            raise self.document.error(
                "trainer.strategy.optimize", strategy.optimize, f"expected one of {sorted(directions)}"
            )
        direction = directions[strategy.optimize]
        if strategy.direction and strategy.direction != direction:
            raise self.document.error(
                "trainer.strategy.direction",
                strategy.direction,
                f"expected {direction!r} for {strategy.optimize}",
            )
        return tuple(metrics), TrainerSpec(template.trainer.seed, strategy.optimize, direction)

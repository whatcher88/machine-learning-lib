"""Check the selected interfaces, then construct the shared request records."""

import inspect
from dataclasses import dataclass, field
from pathlib import Path

from ..contracts import LearnedPostprocessor
from ..pipeline.problems import problem_type
from ..registry import Entry, ParameterError, Registry, RegistryError
from ..types import (
    ComponentSpec,
    DatasetSpec,
    PipelineSpec,
    PreprocessorSpec,
    TaskOptions,
    TrainerSpec,
)
from ._schema import Component, CrossValidation, Dataset, Options, Outputs, Template
from ._yaml import Document


def dataset_spec(
    root: Path, data: Dataset, problem: str, *, processors, eval_filters
) -> DatasetSpec:
    return DatasetSpec(
        source=data.source.name,
        uri=(root / (data.source.uri or data.source.parameters.get("database") or ".")).resolve(),
        source_parameters=data.source.parameters,
        processors=processors,
        validation_size=data.split.validation_size,
        validation_condition=data.split.validation_condition,
        group_column=data.split.group_column,
        stratify=data.split.stratify,
        split_seed=data.split.seed,
        availability_column=data.availability_column,
        eval_filters=tuple(eval_filters),
        scoring_weight_column=data.scoring_weight_column,
        key=tuple(data.key),
        features=tuple(data.features),
        context=tuple(data.context or ()),
        label_condition=data.label.condition,
        label_column=data.label.column,
        label_kind=problem_type(problem).target_kind if data.label.column else "numeric",
        inference_context=tuple(data.inference_context or ()),
        outcomes=tuple(data.outcomes or ()),
        weight_column=data.weight_column,
        outcomes_through=data.outcomes_through,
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

    def select(self, key: str, kind: str, name: str, *, problem=None) -> Entry:
        try:
            entry = self.registry.lookup(kind, name, problem=problem)
        except RegistryError as exc:
            raise self.document.error(key, name, str(exc)) from exc
        self.entries[key] = entry
        return entry

    def component(
        self, key: str, kind: str, item: Component, *, problem=None
    ) -> tuple[Entry, ComponentSpec]:
        entry = self.select(key + ".name", kind, item.name, problem=problem)
        try:
            params = entry.validate(item.parameters)
            if kind == "estimator":
                entry.symbol.validate_parameters(problem, params)
        except ParameterError as exc:
            field_path = f"{key}.parameters.{exc.name}"
            raise self.document.error(field_path, item.parameters[exc.name], str(exc)) from exc
        except ValueError as exc:
            raise self.document.error(key + ".parameters", item.parameters, str(exc)) from exc
        return entry, ComponentSpec(entry.name, params)

    def options(self, task: str, *, segments=None) -> TaskOptions:
        from ..tasks.experiments import resolve_experiment_options, uses_task_settings

        entry = self.select("task", "task", task)
        if uses_task_settings(entry):
            return resolve_experiment_options(self.document, entry, self.registry)
        key = f"tasks.{task}"
        selected = self.document.data.get("tasks", {}).get(task, {})
        declared = selected.get("outputs", {})
        if isinstance(declared, dict):
            for name in declared:
                if name not in Outputs.model_fields:
                    raise self.document.error(
                        f"{key}.outputs.{name}",
                        declared[name],
                        f"Expected one of {sorted(Outputs.model_fields)}",
                    )
        schema = CrossValidation if task == "cross_validation" else Options
        options = self.document.validate(schema, key=key)
        outputs = options.outputs.model_dump(exclude_unset=True)
        if options.outputs.feature_importance:
            outputs["feature_importance"] = options.outputs.feature_importance.model_dump()
        if segments:
            outputs.setdefault("segments", True)
        elif outputs.get("segments"):
            raise self.document.error(
                key + ".outputs.segments", True, "Declare evaluation.segments to request a report"
            )
        if task == "evaluate" and (
            outputs.get("training_history") or outputs.get("feature_importance")
        ):
            raise self.document.error(
                key + ".outputs", outputs, "Evaluation cannot collect fit diagnostics"
            )
        try:
            params = entry.validate(options.parameters)
        except RegistryError as exc:
            raise self.document.error(key + ".parameters", options.parameters, str(exc)) from exc
        if isinstance(options, CrossValidation):
            params = options.model_dump(include={"folds", "splitter", "gap_days"})
        return TaskOptions(score_on=options.score_on, outputs=outputs, parameters=params)

    def dataset(self, root: Path, template: Template) -> DatasetSpec:
        data = template.dataset
        source = self.select("dataset.source.name", "source", data.source.name)
        params = data.source.parameters
        if source.name == "parquet" and (not data.source.uri or params):
            raise self.document.error(
                "dataset.source", params, "Expected a parquet URI without parameters"
            )
        if source.name == "frame" and (data.source.uri or params):
            raise self.document.error(
                "dataset.source", params, "Pass frame data through the Python API"
            )
        if source.name == "duckdb" and (
            not isinstance(params.get("database"), str)
            or not isinstance(params.get("relation"), str)
            or params.get("read_only", True) is not True
            or data.source.uri is not None
            or set(params) - {"database", "relation", "read_only"}
        ):
            raise self.document.error(
                "dataset.source", params, "Expected read-only DuckDB database and relation"
            )
        if inspect.isclass(source.symbol) and inspect.signature(source.symbol).parameters:
            self.component("dataset.source", "source", data.source)
        self.select("dataset.split.method", "splitter", data.split.method)
        processors = tuple(
            self.component(f"dataset.processors.{i}", "processor", item)[1]
            for i, item in enumerate(data.processors or ())
        )
        return dataset_spec(
            root,
            data,
            template.problem,
            processors=processors,
            eval_filters=template.trainer.filters.eval,
        )

    def pipeline(self, template: Template) -> tuple[PipelineSpec, set[str]]:
        entry, estimator = self.component(
            "pipeline.estimator", "estimator", template.pipeline.estimator, problem=template.problem
        )
        caps = entry.capabilities
        calibration = None
        cal_class = None
        if item := template.pipeline.calibration:
            key = "pipeline.calibration"
            settings = item.model_dump(
                include={"scope", "dimension", "min_positives", "min_negatives", "fallback"},
                exclude_none=True,
                exclude_unset=True,
            )
            if item.scope == "global":
                settings.pop("scope", None)
            if duplicate := settings.keys() & item.parameters.keys():
                raise self.document.error(key, sorted(duplicate), "Repeated calibration settings")
            calibrator, calibration = self.component(
                key,
                "calibrator",
                Component(name=item.name, parameters={**item.parameters, **settings}),
            )
            cal_class = calibrator.symbol
            if calibrator.builtin:
                try:
                    instance = calibrator.create(**calibration.parameters)
                except (ValueError, TypeError) as exc:
                    raise self.document.error(key, item.name, str(exc)) from exc
                self._require(
                    key,
                    calibrator,
                    set(instance.context_fields),
                    set(template.dataset.inference_context or ()),
                )
        try:
            problem = problem_type(template.problem)
            problem.check_estimator(caps, calibration=cal_class or False)
        except ValueError as exc:
            raise self.document.error(
                "problem", template.problem, f"{entry.path} supports {sorted(caps.problems)}. {exc}"
            ) from exc

        label = template.dataset.label
        sources = label.model_dump(include={"condition", "column"}, exclude_none=True)
        if len(sources) != 1 or not set(sources) <= problem.label_sources:
            choices = " or ".join(f"dataset.label.{k}" for k in sorted(problem.label_sources))
            raise self.document.error(
                "dataset.label", sources, f"Expected exactly one of {choices}"
            )
        if template.dataset.weight_column and not caps.sample_weight:
            raise self.document.error(
                "dataset.weight_column",
                template.dataset.weight_column,
                "Estimator does not support sample weights",
            )
        if label.column and label.column in (template.dataset.inference_context or ()):
            raise self.document.error(
                "dataset.inference_context", label.column, "An outcome cannot be an inference input"
            )
        groups = []
        remaining = set(template.dataset.features)
        for i, group in enumerate(template.pipeline.preprocessors or ()):
            key = f"pipeline.preprocessors.{i}"
            if not set(group.columns) <= remaining or len(set(group.columns)) != len(group.columns):
                raise self.document.error(
                    key + ".columns",
                    group.columns,
                    "Expected distinct unused features",
                )
            remaining.difference_update(group.columns)
            transforms = tuple(
                self.component(f"{key}.steps.{j}", "preprocessor", step)[1]
                for j, step in enumerate(group.steps)
            )
            groups.append(PreprocessorSpec(tuple(group.columns), transforms))
        available = set(caps.fields_for(template.problem))
        if calibration:
            if "probability" in available:
                available.add("raw_probability")
            available.add("probability")
        steps = []
        for index, step in enumerate(template.pipeline.postprocessors or ()):
            key = f"pipeline.postprocessors.{index}"
            entry, spec = self.component(key, "postprocessor", step)
            if (step.window_days or step.fit_on) and not issubclass(
                entry.symbol, LearnedPostprocessor
            ):
                raise self.document.error(
                    key, step.name, "Only a learned postprocessor can use a correction window"
                )
            try:
                stage = entry.create(**spec.parameters) if entry.builtin else entry.symbol
            except (TypeError, ValueError) as exc:
                raise self.document.error(key, step.name, str(exc)) from exc
            self._require(key, entry, stage.requires, available)
            self._require(
                key,
                entry,
                set(stage.context_fields),
                set(template.dataset.inference_context or ()),
            )
            observed = getattr(stage, "observed_field", None)
            if observed and observed not in (template.dataset.context or ()):
                raise self.document.error(key, step.name, f"Expected observed context {observed}")
            if available.intersection(stage.produces):
                raise self.document.error(key, step.name, "Would overwrite prediction fields")
            available.update(stage.produces)
            steps.append(spec)
        return PipelineSpec(
            estimator,
            postprocessors=tuple(steps),
            preprocessors=tuple(groups),
            calibration=calibration,
            inference_context=tuple(template.dataset.inference_context or ()),
            positive_class=label.positive_class,
            classes=tuple(label.classes or ()),
            units=label.units,
            scale=label.scale,
        ), available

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
            if metric.policy and metric.name != "recall_at_1pct_fpr":
                raise self.document.error(
                    key + ".policy", metric.policy, "Metric has no operating point"
                )
            if entry.kind == "metric":
                required = {entry.options["input"]}
                produced = {entry.name: entry.options["direction"]}
            else:
                required, produced = entry.symbol.requires, entry.symbol.produces
            self._require(key, entry, required, available)
            if template.dataset.scoring_weight_column:
                supported = (
                    "sample_weight" in inspect.signature(entry.symbol).parameters
                    if entry.kind == "metric"
                    else entry.symbol.supports_sample_weight
                )
                if not supported:
                    raise self.document.error(key, entry.name, "Does not support scoring weights")
            if metric.input is not None and metric.input not in required:
                raise self.document.error(
                    key + ".input", metric.input, f"expected {sorted(required)}"
                )
            if metric.direction and set(produced.values()) != {metric.direction}:
                raise self.document.error(
                    key + ".direction", metric.direction, f"declared directions: {produced}"
                )
            for score, direction in produced.items():
                if score in directions:
                    raise self.document.error(
                        key + ".name", entry.name, f"duplicate score {score!r}"
                    )
                directions[score] = direction
            metrics.append(spec)

        strategy = template.trainer.strategy
        if missing := set(strategy.tie_break) - directions.keys():
            raise self.document.error(
                "trainer.strategy.tie_break", sorted(missing), "Unknown tie-break metric"
            )
        if strategy.optimize not in directions:
            raise self.document.error(
                "trainer.strategy.optimize",
                strategy.optimize,
                f"expected one of {sorted(directions)}",
            )
        direction = directions[strategy.optimize]
        if strategy.direction and strategy.direction != direction:
            raise self.document.error(
                "trainer.strategy.direction",
                strategy.direction,
                f"expected {direction!r} for {strategy.optimize}",
            )
        sampling = None
        if template.trainer.sampling:
            entry, sampling = self.component(
                "trainer.sampling", "sampler", template.trainer.sampling
            )
            if template.dataset.weight_column and not getattr(
                entry.symbol, "supports_sample_weight", False
            ):
                raise self.document.error(
                    "trainer.sampling",
                    template.trainer.sampling.name,
                    "Sampling and weights require explicit alignment",
                )
        policy = template.trainer
        if policy.name:
            self.select("trainer.name", "trainer", policy.name)
        calibration = template.pipeline.calibration
        calibration_days = (
            calibration.window_days if calibration else None
        ) or policy.calibration_days
        if (
            calibration
            and calibration.window_days
            and policy.calibration_days
            and calibration.window_days != policy.calibration_days
        ):
            raise self.document.error(
                "trainer.calibration_days", calibration_days, "Conflicting windows"
            )
        learned = any(
            e.kind == "postprocessor" and issubclass(e.symbol, LearnedPostprocessor)
            for e in self.entries.values()
        )
        if bool(calibration) != bool(calibration_days):
            raise self.document.error(
                "pipeline.calibration",
                calibration_days,
                "Expected a calibration window and calibrator together",
            )
        windows = {
            step.window_days for step in template.pipeline.postprocessors or () if step.window_days
        }
        if policy.correction_days:
            windows.add(policy.correction_days)
        if len(windows) > 1:
            raise self.document.error(
                "trainer.correction_days", sorted(windows), "Conflicting correction windows"
            )
        correction_days = next(iter(windows), 0)
        if learned != bool(correction_days):
            raise self.document.error(
                "trainer.correction_days",
                correction_days,
                "Expected correction window and learned step together",
            )
        estimator = self.entries["pipeline.estimator.name"]
        if policy.inner_validation_days and not estimator.capabilities.stopping:
            raise self.document.error(
                "trainer.inner_validation_days",
                policy.inner_validation_days,
                "Estimator does not support stopping",
            )
        return tuple(metrics), TrainerSpec(
            template.trainer.seed,
            strategy.optimize,
            direction,
            tuple(template.trainer.filters.train),
            sampling,
            gap_days=policy.gap_days,
            inner_validation_days=policy.inner_validation_days,
            calibration_days=calibration_days,
            correction_days=correction_days,
            tie_break=tuple(strategy.tie_break),
            name=policy.name,
            patience=policy.patience,
            max_epochs=policy.max_epochs,
            batch_size=policy.loader.batch_size,
            shuffle=policy.loader.shuffle,
            loss=policy.optimization.loss,
            optimizer=policy.optimization.optimizer.name,
            learning_rate=policy.optimization.optimizer.lr,
        )

"""Project settings, template resolution and frozen plan replay."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import TypeAdapter

from ..evaluation import metric_definitions
from ..pipeline.compatibility import estimator_path
from ..registry import Registry, RegistryError
from ..registry.catalog import GIVE_WAY
from ..types import BoardSpec, ResolvedRequest, TaskOptions
from ._identity import Resolution
from ._resolve import Selection
from ._schema import Leaderboard, Marker, Source, Template
from ._yaml import ConfigError, Document, load_template, read_yaml

if TYPE_CHECKING:
    from ..ranking import Board


def _mapping(data: dict, key: str) -> dict:
    """Return a section of an unchecked config. The schema reports malformed ones later."""
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def _declared_board(data: dict) -> str | None:
    """Return the leaderboard that an unchecked config names."""
    name = _mapping(data, "leaderboard").get("name")
    return name.strip() if isinstance(name, str) else None


def _board_error(path: Path, block: str, value: object, reason: str) -> ConfigError:
    return ConfigError(f"{path}: {block} = {value!r}: {reason}")


def _board_metrics(board: "Board") -> tuple[tuple[str, str], ...]:
    """Every metric of a leaderboard after the block that lists it."""
    listed = board.metrics
    return (
        ("metrics.primary", listed.primary),
        *(("metrics.tie_break", name) for name in listed.tie_break),
        *(("metrics.auxiliary", name) for name in listed.auxiliary),
    )


def _board_outputs(options: TaskOptions, task: str) -> TaskOptions:
    """A leaderboard scores the predictions, and a fit always keeps its history."""
    outputs = {**options.outputs, "predictions": True}
    if task != "evaluate":  # It fits nothing.
        outputs["training_history"] = outputs.get("training_history") or "selected"
    return replace(options, outputs=outputs)


@dataclass(frozen=True)
class Project:
    root: Path
    marker: Marker
    registry: Registry
    # The folder of mlproject.yaml. Models that share that file also share the
    # leaderboards and image files next to it.
    shared: Path | None = None

    @property
    def settings_root(self) -> Path:
        return self.shared or self.root

    def settings(self) -> str:
        """Return the settings of this project alone, for a worker with an older library.

        Leave out tracking. The process that saves the run publishes it.
        """
        return self.marker.model_dump_json(exclude_unset=True, exclude={"tracking"})

    @property
    def templates(self) -> Path:
        return (self.root / self.marker.templates).resolve()

    @property
    def leaderboards(self) -> Path:
        return (self.settings_root / self.marker.leaderboards).resolve()

    @property
    def board_file(self) -> Path:
        """The leaderboard that a model folder holds for all of its configs."""
        return self.root / "leaderboard.yaml"

    def board_name(self) -> str | None:
        """Return the name of the leaderboard of this folder, or None without its file."""
        if not self.board_file.is_file():
            return None
        name = read_yaml(self.board_file)[0].get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{self.board_file}: expected a name")
        return name.strip()

    def board_path(self, name: str | None) -> Path:
        """Return the file of a leaderboard: the one of this folder, or a shared one."""
        if self.board_file.is_file():
            return self.board_file
        return self.leaderboards / f"{name}.yaml"

    def _membership(self, doc: Document, declared: Leaderboard | None) -> Leaderboard | None:
        """Put every config of a folder on the leaderboard of that folder."""
        name = self.board_name()
        if name is None:
            if declared is None or declared.name:
                return declared
            if not declared.enabled:
                return None  # A trial that stays out of a ranking needs no leaderboard.
            hint = "Name a leaderboard, or add leaderboard.yaml to the folder of the model"
            raise doc.error("leaderboard.name", "<missing>", hint)
        if declared and declared.name not in (None, name):
            reason = f"The leaderboard of this folder is {name}"
            raise doc.error("leaderboard.name", declared.name, reason)
        return Leaderboard(name=name, enabled=declared.enabled if declared else True)

    @property
    def results_path(self) -> Path:
        return (self.root / self.marker.results.path).resolve()

    def blocks(self, name: str | None = None) -> "Board | None":
        """Return the leaderboard of the folder, or the shared one, if its file has blocks."""
        from ..ranking import read_blocks

        if not name and not self.board_file.is_file():
            return None
        path = self.board_path(name)
        if not path.is_file():
            return None
        data, _ = read_yaml(path)
        try:
            board = read_blocks(data)
        except ValueError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
        if board and path != self.board_file and board.name != name:
            # The same rule as in board_spec.
            raise _board_error(
                path, "name", board.name, "Leaderboard name differs from its filename"
            )
        return board

    def board_uri(self, model: str) -> str | None:
        """Return the S3 file that the leaderboard of a config names as its source."""
        board = self.blocks(_declared_board(self._document(model).data))
        uri = board.dataset.source.uri if board else None
        return uri if uri and uri.startswith("s3://") else None

    def scoring_board(
        self, problem: str, *, name: str | None = None, files: Mapping | None = None
    ) -> BoardSpec | None:
        """Check the blocks of a leaderboard and return what it fixes for every entry.

        Files has the local copies of S3 sources that were downloaded.
        """
        board = self.blocks(name)
        if board is None:
            return None
        path = self.board_path(name)
        self._check_board_metrics(path, board)
        rows = self._board_rows_file(path, board.dataset.source.uri, files)
        dataset = self._board_dataset(path, board, rows, problem)
        self._check_board_answer(path, board, dataset["label_dtype"])
        self._check_board_columns(path, board, rows, dataset)
        return BoardSpec(
            name=board.name,
            version=board.version,
            uri=str(rows),
            primary=board.metrics.primary,
            where=board.metrics.where,
            tie_break=board.metrics.tie_break,
            auxiliary=board.metrics.auxiliary,
            **dataset,
        )

    def _check_board_metrics(self, path: Path, board: "Board") -> None:
        """Every metric is a plain one, and those that rank have a better side."""
        for block, name in _board_metrics(board):
            try:
                entry = self.registry.lookup("evaluation", name)
            except RegistryError as exc:
                raise _board_error(path, block, name, str(exc)) from exc
            if name in GIVE_WAY and not entry.path.startswith("machine_learning_lib."):
                reason = (
                    f"This project defines its own {name} in {entry.path}, and a leaderboard "
                    "measures every entry with the built-in one. Rename the metric of the "
                    "project, or use another name in the leaderboard"
                )
                raise _board_error(path, block, name, reason)
            if entry.kind != "metric" or entry.options["input"].startswith("context."):
                reason = "A leaderboard takes a plain metric that reads no context column"
                raise _board_error(path, block, name, reason)
            if block != "metrics.auxiliary" and entry.options.get("direction") is None:
                reason = "This metric has no better side, so it cannot decide a ranking"
                raise _board_error(path, block, name, reason)

    def _check_board_answer(self, path: Path, board: "Board", dtype: str) -> None:
        """A forecast is a number, so it cannot be compared with a true or false answer."""
        if dtype != "bool":
            return
        for block, name in _board_metrics(board):
            if self.registry.lookup("evaluation", name).options["input"] == "value":
                reason = (
                    "This metric compares numbers, so dataset.label.dtype must be int or float, "
                    "not bool"
                )
                raise _board_error(path, block, name, reason)

    def _board_rows_file(self, path: Path, uri: str, files: Mapping | None) -> Path:
        """Return the local file of the rows of a leaderboard."""
        from ..data.parquet import cached_file

        if uri.startswith("s3://"):
            try:
                return Path((files or {}).get(uri) or cached_file(uri))
            except (OSError, ValueError) as exc:
                raise _board_error(path, "dataset.source.uri", uri, str(exc)) from exc
        rows = (self.root / uri).resolve()
        if not rows.exists():
            raise _board_error(path, "dataset.source.uri", uri, "File not found")
        return rows

    def _board_dataset(self, path: Path, board: "Board", rows: Path, problem: str) -> dict:
        """Return the key, label and partitions: what the file says, else what the rows say."""
        from duckdb import Error

        from ..data.saved import prepared_section

        data = board.dataset
        key, test, validation = data.key, data.source.test, data.source.validation
        label = data.label.model_dump() if data.label else None
        if None in (key, label, test, validation) and rows.is_file():
            try:
                saved = prepared_section(rows, None, problem) or {}
            except Error as exc:
                reason = str(exc).splitlines()[0]
                raise _board_error(path, "dataset.source.uri", data.source.uri, reason) from exc
            key = key or saved.get("key")
            label = label or saved.get("label")
            test = test or saved.get("source", {}).get("test")
            validation = validation or saved.get("split", {}).get("validation_condition")
        for block, value in (
            ("dataset.key", key),
            ("dataset.label", label),
            ("dataset.source.test", test),
        ):
            if value is None:
                hint = "Declare it, or use rows from ml task prepare"
                raise _board_error(path, block, "<missing>", hint)
        return {
            "key": tuple(key),
            "label": label["definition"],
            "label_dtype": label["dtype"],
            "test": test,
            "validation": validation,
        }

    def _check_board_columns(
        self, path: Path, board: "Board", rows: Path, dataset: dict
    ) -> None:
        """The key and the answer are columns of the rows, and every condition compiles."""
        from duckdb import Error

        from ..data.expressions import bind_condition
        from ..evaluation.entry import board_schema

        try:
            schema = board_schema(str(rows))
        except (Error, OSError) as exc:
            uri, reason = board.dataset.source.uri, str(exc).splitlines()[0]
            raise _board_error(path, "dataset.source.uri", uri, reason) from exc
        if unknown := [column for column in dataset["key"] if column not in schema]:
            raise _board_error(path, "dataset.key", unknown, "The rows lack these columns")
        if dataset["label"] not in schema:
            reason = "Expected one column of the rows"
            raise _board_error(path, "dataset.label.definition", dataset["label"], reason)
        conditions = {
            "dataset.source.test": dataset["test"],
            "dataset.source.validation": dataset["validation"],
            "metrics.where": board.metrics.where,
            **{f"segments.{name}": where for name, where in board.segments.items()},
        }
        for block, condition in conditions.items():
            if condition is None:
                continue
            try:
                bind_condition(condition, schema)
            except ValueError as exc:
                raise _board_error(path, block, condition, str(exc)) from exc

    def validate(self, model: str, **kwargs):
        from ..api import validate

        return validate(model, project=self, **kwargs)

    def run(self, model: str, **kwargs):
        from ..api import run

        return run(model, project=self, **kwargs)

    def submit(self, model: str, **kwargs):
        from ..api import submit

        return submit(model, project=self, **kwargs)

    def run_handle(self, run_id: str, **kwargs):
        from ..api import run_handle

        return run_handle(run_id, project=self, **kwargs)

    def sync(self, **kwargs):
        from ..api import sync

        return sync(project=self, **kwargs)

    def load(self, uri, **kwargs):
        from ..api import load

        return load(uri, project=self, **kwargs)

    def list_experiments(self, **kwargs):
        from ..api import list_experiments

        return list_experiments(project=self, **kwargs)

    def get_experiment(self, experiment_id: str, **kwargs):
        from ..api import get_experiment

        return get_experiment(experiment_id, project=self, **kwargs)

    def finish_experiment(self, experiment_id: str, **kwargs):
        from ..api import finish_experiment

        return finish_experiment(experiment_id, project=self, **kwargs)

    def get_run(self, run_id: str):
        from ..api import get_run

        return get_run(run_id, project=self)

    def export(self, run_id: str, name="model", **kwargs):
        from ..api import export

        return export(run_id, name, project=self, **kwargs)

    def restore_request(self, plan: dict, *, package_digest: str | None = None) -> ResolvedRequest:
        """Rebind a previously trusted execution plan without reading mutable templates."""
        if (
            plan.get("schema_version") != 1
            or plan.get("project_name") != self.marker.project_name
            or plan.get("components_package") != self.registry.package
            or plan.get("package_digest") != package_digest
            or (self.registry.package and not package_digest)
        ):
            raise ValueError("Incompatible project or wheel identity for execution plan")
        # Check the raw plan before rebinding components or dropping unknown fields.
        if plan["dataset"].get("processors", []) != [] or any(
            item["kind"] == "processor" for item in plan["components"].values()
        ):
            raise ValueError(
                "Cannot replay dataset.processors. Use the original environment or prepare "
                "the snapshot upstream and create a new run."
            )
        for component in plan["components"].values():
            kind, name, recorded = component["kind"], component["name"], component["path"]
            entry = self.registry.lookup(kind, name, problem=plan["problem"])
            if kind == "estimator":
                recorded = estimator_path(name, plan["problem"], recorded)
            if entry.path != recorded:
                raise ValueError(f"Unexpected component implementation for {entry.name}")
        return TypeAdapter(ResolvedRequest).validate_json(json.dumps(plan), strict=True)

    def build_pipeline(self, request: ResolvedRequest):
        from ..pipeline import build_pipeline

        return build_pipeline(request.pipeline, problem=request.problem, registry=self.registry)

    def replay_plan(self, plan: dict, *, package_digest, request_id, segments=None) -> Resolution:
        """Rebuild a report from a trusted training plan without consulting mutable YAML."""
        original = self.restore_request(plan, package_digest=package_digest)
        if original.task != "train":
            raise ConfigError("A frozen report needs a training run")
        entries = {
            path: self.registry.lookup(item["kind"], item["name"], problem=original.problem)
            for path, item in plan["components"].items()
        }
        entries["task"] = self.registry.lookup("task", "evaluate")
        if segments is None:
            segments = original.segments
        outputs = {"segments": True} if segments else {}
        request = replace(
            original,
            task="evaluate",
            request_id=request_id,
            segments=tuple(segments) if isinstance(segments, list) else segments,
            options=TaskOptions(score_on=original.options.score_on, outputs=outputs),
        )
        return Resolution(
            request,
            plan.get("sources", {}),
            plan.get("parent_digests", {}),
            entries,
            None,
            metric_definitions(request.evaluation, self.registry),
        )

    def load_pipeline(self, reader):
        from ..pipeline import load_pipeline

        return load_pipeline(reader, registry=self.registry)

    def _document(self, model: str) -> Document:
        if not model or Path(model).name != model:
            raise ConfigError(f"expected a template name, got {model!r}")
        path = self.templates / f"{model}.yaml"
        if not path.is_file():
            choices = sorted(p.stem for p in self.templates.glob("*.yaml"))
            raise ConfigError(f"{path}: unknown template {model!r}, available: {choices}")
        return load_template(path)

    def s3_source(self, model: str) -> str | None:
        """Return the S3 file that a config names as its source."""
        dataset = _mapping(self._document(model).data, "dataset")
        uri = _mapping(dataset, "source").get("uri")
        return uri if isinstance(uri, str) and uri.startswith("s3://") else None

    def reference(self, model: str) -> str | None:
        """Return the config that the leaderboard of this one compares against."""
        declared = _declared_board(self._document(model).data)
        name = self.board_name() or declared
        path = self.board_path(name)
        return read_yaml(path)[0].get("reference") if name and path.is_file() else None

    def is_prepared(self, model: str) -> bool:
        """Tell whether a config leaves the key and label to ml task prepare."""
        return not _mapping(self._document(model).data, "dataset").keys() & {"key", "label"}

    def _template(self, model: str, files: Mapping | None = None) -> tuple[Document, Template]:
        """Read a config. Files has the local copies of S3 sources that were downloaded."""
        doc = self._document(model)
        self._measure_by_board(doc)
        if not _mapping(_mapping(doc.data, "dataset"), "source"):
            return doc, doc.validate(Template)
        if uri := self.s3_source(model):
            from ..data.parquet import cached_file

            local = (files or {}).get(uri) or str(cached_file(uri))
            origin = doc.sources["dataset.source.uri"]
            doc.merge(doc.data, {"dataset": {"source": {"uri": local}}}, origin)
        if self.is_prepared(model):
            self._complete(doc)
        return doc, doc.validate(Template)

    def _measure_by_board(self, doc: Document) -> None:
        """Take the metrics and the objective of a config from the blocks of its leaderboard."""
        name = _declared_board(doc.data)
        board = self.blocks(name)
        if board is None:
            return
        for key in ("trainer.strategy", "evaluation", "dataset.scoring_weight_column"):
            section, _, field = key.rpartition(".")
            data = _mapping(doc.data, section) if section else doc.data
            if field in data:
                reason = f"The leaderboard {board.name} sets the metrics and the objective"
                raise doc.error(key, data[field], f"{reason}. Remove {key}")
        # Scores of a class are about class 1 unless a config says another, for every label form.
        positive = _mapping(_mapping(doc.data, "dataset"), "label").get("positive_class")
        if positive not in (None, 1):
            key = "dataset.label.positive_class"
            reason = f"The leaderboard {board.name} measures the positive class 1. Remove {key}"
            raise doc.error(key, positive, reason)
        patch = {"evaluation": {"metrics": [{"name": metric} for metric in board.names]}}
        # The schema reports a trainer that is not a mapping, so leave that one as it is.
        if isinstance(doc.data.setdefault("trainer", {}), dict):
            strategy = {
                "optimize": board.metrics.primary,
                "tie_break": list(board.metrics.tie_break),
            }
            patch["trainer"] = {"strategy": strategy}
        doc.merge(doc.data, patch, self.board_path(name))

    def _complete(self, doc: Document) -> None:
        """Take the key, label and partitions from rows saved by ml task prepare."""
        from duckdb import Error

        from ..data.saved import prepared_section

        dataset = doc.data["dataset"]
        source = doc.validate(Source, key="dataset.source")
        relation = source.parameters.get("relation")
        location = source.uri if source.name == "parquet" else source.parameters.get("database")
        if source.name not in ("parquet", "duckdb") or not isinstance(location, str):
            return  # The schema reports the missing key and label.
        path = self.root / location
        if not path.is_file():
            raise doc.error("dataset.source", location, "File not found")
        try:
            section = prepared_section(path, relation, doc.data.get("problem"))
        except Error as exc:
            reason = str(exc).splitlines()[0]
            raise doc.error("dataset.source", relation or location, reason) from exc
        if section is None:
            hint = "Declare key and label, or use rows from ml task prepare"
            raise doc.error("dataset.key", "<missing>", hint)
        # Whatever the config declares wins over the saved partitions.
        missing = {k: v for k, v in section.items() if k not in dataset}
        missing["source"] = {
            k: v for k, v in section["source"].items() if k not in dataset["source"]
        }
        doc.merge(doc.data, {"dataset": missing}, path)

    def model_extras(self, model: str, files: Mapping | None = None) -> tuple[str, ...]:
        """Select optional built-in dependencies before installing the project wheel."""
        doc, template = self._template(model, files)
        registry = Registry()
        try:
            name = registry.estimator_name(template.pipeline.estimator.name, template.problem)
        except RegistryError as exc:
            raise doc.error("problem", template.problem, str(exc)) from exc
        for entry in registry.components("estimator"):
            if entry.name == name:
                dependency = entry.options.get("dependency")
                return (dependency,) if dependency else ()
        return ()  # A project estimator declares its requirements through its wheel.

    def plan(
        self,
        model: str,
        *,
        request_id: str | None = None,
        task: str = "train",
        profile: str | None = None,
        files: Mapping | None = None,
    ) -> Resolution:
        """Resolve a template and retain field origins and selected exports."""
        doc, template = self._template(model, files)
        declared = template.leaderboard.name if template.leaderboard else None
        board = self.scoring_board(template.problem, name=declared, files=files)
        chosen = template.profile if profile is None else profile
        if chosen not in self.marker.profiles:
            raise doc.error("profile", chosen, f"expected one of {sorted(self.marker.profiles)}")
        compute = self.marker.profiles[chosen]
        if request_id is not None and (not isinstance(request_id, str) or not request_id.strip()):
            raise ConfigError(f"expected a nonempty request_id, got {request_id!r}")

        selection = Selection(doc, self.registry)
        segments = template.evaluation.segments
        options = selection.options(task, segments=segments)
        if board:
            options = _board_outputs(options, task)
        pipeline, fields = selection.pipeline(template)
        metrics, trainer = selection.scores(template, fields)
        request = ResolvedRequest(
            request_id=request_id or str(uuid4()),
            project_name=self.marker.project_name,
            model_name=template.model_name,
            profile=chosen,
            backend=compute.backend,
            resources=compute.model_dump(exclude={"backend"}, exclude_none=True),
            components_package=self.registry.package,
            problem=template.problem,
            dataset=selection.dataset(self.root, template),
            pipeline=pipeline,
            trainer=replace(trainer, device=getattr(compute, "device", None) or "cpu"),
            evaluation=metrics,
            options=options,
            task=task,
            schema_version=template.schema_version,
            segments=tuple(segments) if isinstance(segments, list) else segments,
            board=board,
        )
        return Resolution(
            request,
            doc.sources,
            doc.parent_digests,
            selection.entries,
            self._membership(doc, template.leaderboard),
            metric_definitions(metrics, self.registry),
            task_logging=template.tasks.get(task, {}).get("log_to_leaderboard"),
        )

    def resolve(
        self,
        model: str,
        *,
        request_id: str | None = None,
        task: str = "train",
        profile: str | None = None,
    ) -> ResolvedRequest:
        return self.plan(model, request_id=request_id, task=task, profile=profile).request

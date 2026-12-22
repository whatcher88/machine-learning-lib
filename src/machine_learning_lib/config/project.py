"""Project settings, template resolution and frozen plan replay."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from ..evaluation import metric_definitions
from ..pipeline.compatibility import estimator_path
from ..registry import Registry, RegistryError
from ..types import ResolvedRequest, TaskOptions
from ._identity import Resolution
from ._resolve import Selection
from ._schema import Marker, Template
from ._yaml import ConfigError, Document, load_template


@dataclass(frozen=True)
class Project:
    root: Path
    marker: Marker
    registry: Registry

    @property
    def templates(self) -> Path:
        return (self.root / self.marker.templates).resolve()

    @property
    def leaderboards(self) -> Path:
        return (self.root / self.marker.leaderboards).resolve()

    @property
    def results_path(self) -> Path:
        return (self.root / self.marker.results.path).resolve()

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

    def _use_dataset(self, doc: Document, dataset_id: str) -> None:
        """Complete a config that declares only features with its saved dataset."""
        from ..data.saved import DATABASE, saved_section

        declared = doc.data.get("dataset") or {}
        if not isinstance(declared, dict):
            return  # The schema reports the malformed section.
        for key in ("source", "split", "train_period", "test_period"):
            if key in declared:
                raise doc.error(
                    f"dataset.{key}", declared[key], "Remove it to train with --dataset-id"
                )
        path = self.root / DATABASE
        section = saved_section(path, dataset_id, doc.data.get("problem"))
        missing = {k: v for k, v in section.items() if k not in declared}
        doc.merge(doc.data, {"dataset": missing}, path)

    def _template(self, model: str, dataset_id: str | None = None) -> tuple[Document, Template]:
        if not model or Path(model).name != model:
            raise ConfigError(f"expected a template name, got {model!r}")
        path = self.templates / f"{model}.yaml"
        if not path.is_file():
            choices = sorted(p.stem for p in self.templates.glob("*.yaml"))
            raise ConfigError(f"{path}: unknown template {model!r}, available: {choices}")
        doc = load_template(path)
        if dataset_id is not None:
            self._use_dataset(doc, dataset_id)
        elif isinstance(section := doc.data.get("dataset"), dict) and not (
            section.keys() & {"source", "train_period", "test_period"}
        ):
            raise doc.error("dataset.source", "<missing>", "Declare it or train with --dataset-id")
        return doc, doc.validate(Template)

    def model_extras(self, model: str, dataset_id: str | None = None) -> tuple[str, ...]:
        """Select optional built-in dependencies before installing the project wheel."""
        doc, template = self._template(model, dataset_id)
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
        dataset_id: str | None = None,
    ) -> Resolution:
        """Resolve a template and retain field origins and selected exports."""
        doc, template = self._template(model, dataset_id)
        chosen = template.profile if profile is None else profile
        if chosen not in self.marker.profiles:
            raise doc.error("profile", chosen, f"expected one of {sorted(self.marker.profiles)}")
        compute = self.marker.profiles[chosen]
        if request_id is not None and (not isinstance(request_id, str) or not request_id.strip()):
            raise ConfigError(f"expected a nonempty request_id, got {request_id!r}")

        selection = Selection(doc, self.registry)
        segments = template.evaluation.segments
        options = selection.options(task, segments=segments)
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
        )
        return Resolution(
            request,
            doc.sources,
            doc.parent_digests,
            selection.entries,
            template.leaderboard,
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

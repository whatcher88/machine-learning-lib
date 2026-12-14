"""Project-bound resolution with no execution, storage, or environment mutation."""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from ..evaluation import metric_definitions
from ..registry import Registry
from ..types import ResolvedRequest, TaskOptions
from ._identity import Resolution
from ._resolve import Selection
from ._schema import Marker, Template
from ._yaml import ConfigError, Document, load_template, read_yaml

__all__ = ["ConfigError", "Project", "Resolution", "discover_project", "open_project", "resolve"]


def discover_project(project: str | Path | None = None, *, start: Path | None = None) -> Path:
    """Return a marker directory. Never implicitly select a descendant."""
    selected = project if project is not None else os.environ.get("ML_PROJECT")
    if selected is not None:
        path = Path(selected).expanduser().resolve()
        marker = path if path.name == "mlproject.yaml" else path / "mlproject.yaml"
        if not marker.is_file():
            raise ConfigError(f"expected project marker at {marker}")
        return marker.parent

    cwd = (start or Path.cwd()).resolve()
    for root in (cwd, *cwd.parents):
        if (root / "mlproject.yaml").is_file():
            return root
    candidates = sorted(str(p.parent) for p in cwd.rglob("mlproject.yaml") if p.is_file())
    raise ConfigError(
        f"no mlproject.yaml above {cwd}, select a project explicitly. Candidates: {candidates}"
    )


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

    def load(self, uri, **kwargs):
        from ..api import load

        return load(uri, project=self, **kwargs)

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
        for component in plan["components"].values():
            entry = self.registry.lookup(component["kind"], component["name"])
            if entry.path != component["path"]:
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
            path: self.registry.lookup(item["kind"], item["name"])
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

    def _template(self, model: str) -> tuple[Document, Template]:
        if not model or Path(model).name != model:
            raise ConfigError(f"expected a template name, got {model!r}")
        path = self.templates / f"{model}.yaml"
        if not path.is_file():
            choices = sorted(p.stem for p in self.templates.glob("*.yaml"))
            raise ConfigError(f"{path}: unknown template {model!r}, available: {choices}")
        doc = load_template(path)
        return doc, doc.validate(Template)

    def model_extras(self, model: str) -> tuple[str, ...]:
        """Select optional built-in dependencies before installing the project wheel."""
        _, template = self._template(model)
        for entry in Registry().components("estimator"):
            if entry.name == template.pipeline.estimator.name:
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
    ) -> Resolution:
        """Resolve a template and retain field origins and selected exports."""
        doc, template = self._template(model)
        weight = template.evaluation.weight_by
        if weight is not None:
            if template.dataset.scoring_weight_column not in (None, weight):
                raise doc.error("evaluation.weight_by", weight, "Conflicting scoring weights")
            template.dataset.scoring_weight_column = weight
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


def open_project(project: str | Path | None = None) -> Project:
    root = discover_project(project)
    marker = root / "mlproject.yaml"
    data, _ = read_yaml(marker)
    config = Document(marker, data).validate(Marker)
    package = config.components.package if config.components else None
    return Project(root, config, Registry(package))


def resolve(
    model: str,
    *,
    project: str | Path | None = None,
    request_id: str | None = None,
    task: str = "train",
    profile: str | None = None,
) -> ResolvedRequest:
    return open_project(project).resolve(model, request_id=request_id, task=task, profile=profile)

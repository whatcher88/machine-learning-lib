"""The request of an entry: a saved package, or one saved model, on the leaderboard of a folder.

An entry has no config. The leaderboard file of the folder gives the rows, the answer and the
metrics, and the saved models give the input columns.
"""

from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from ..evaluation import metric_definitions
from ..pipeline.problems import problem_type
from ..registry import Entry
from ..types import (
    ComponentSpec,
    DatasetSpec,
    PipelineSpec,
    ResolvedRequest,
    TaskOptions,
    TrainerSpec,
)
from ._identity import Resolution
from ._schema import Leaderboard
from ._yaml import ConfigError
from .project import _board_outputs

KINDS = ("package", "model")


def _who(entry: Mapping, model: Mapping) -> str:
    """Name a model of an entry in a message."""
    if entry["kind"] == "package":
        return f"The model {model['name']!r} of the package {entry['name']}"
    return f"The model {entry['name']}"


def _profile(project, name: str | None):
    """Return the named profile, or the first local one. An entry runs on this machine."""
    profiles = project.marker.profiles
    if name is None:
        name = next((key for key, value in profiles.items() if value.backend == "local"), None)
        if name is None:
            raise ConfigError(
                "An entry runs on this machine, and mlproject.yaml has no local profile. "
                f"Its profiles are {sorted(profiles)}"
            )
    elif name not in profiles:
        raise ConfigError(f"profile = {name!r}: expected one of {sorted(profiles)}")
    if profiles[name].backend != "local":
        raise ConfigError(
            f"profile = {name!r}: an entry runs on this machine. Name a local profile, or none"
        )
    return name, profiles[name]


def _board(project, problem: str, score_on: str, files: Mapping | None):
    """Return the leaderboard of the folder, which must have blocks and the asked rows."""
    board = project.scoring_board(problem, files=files)
    file = project.board_file
    if board is None:
        if not file.is_file():
            raise ConfigError(
                f"{file}: an entry enters the leaderboard of its folder, and this folder has none"
            )
        raise ConfigError(
            f"{file}: an entry is scored on the rows of the leaderboard, so the file needs "
            "a dataset block and a metrics block"
        )
    if score_on == "validation" and board.validation is None:
        raise ConfigError(
            f"{file}: the leaderboard {board.name} has no validation rows. "
            "Declare dataset.source.validation, or score the entry on test"
        )
    return board


def _each_once(entry: Mapping, schemas: Mapping, read) -> tuple[str, ...]:
    """The columns that the models read, each once, in the order first seen."""
    seen: dict[str, None] = {}
    for model in entry["models"]:
        seen.update(dict.fromkeys(read(schemas[model["sha256"]])))
    return tuple(seen)


def _inputs(schema: Mapping) -> tuple[str, ...]:
    return tuple(schema["inputs"]["names"])


def _context(schema: Mapping) -> tuple[str, ...]:
    return tuple(schema["inference_context"])


def _check_columns(entry: Mapping, schemas: Mapping, board) -> None:
    """Every column a model reads is in the dataset of the leaderboard, and none is the answer."""
    from ..evaluation.entry import board_schema

    columns = None
    for model in entry["models"]:
        schema = schemas[model["sha256"]]
        needed = (*_inputs(schema), *_context(schema))
        if board.label in needed:
            raise ConfigError(
                f"{_who(entry, model)} reads the answer of the leaderboard {board.name}: "
                f"{board.label!r}"
            )
        if columns is None:
            columns = board_schema(board.uri)
        for column in needed:
            if column not in columns:
                raise ConfigError(
                    f"{_who(entry, model)} needs the column {column!r}, and the dataset of the "
                    f"leaderboard {board.name} has no such column"
                )


def entry_resolution(
    project,
    entry: Mapping,
    schemas: Mapping[str, Mapping],
    *,
    score_on: str = "test",
    profile: str | None = None,
    request_id: str | None = None,
    files: Mapping | None = None,
) -> Resolution:
    """Build the evaluate request of an entry. No model is opened and no row is read.

    Entry is the description of a saved package or of one saved model. Schemas has the
    schema.json of each model by its SHA-256. Files has the local copies of S3 sources.
    """
    kind, models = entry.get("kind"), entry.get("models") or ()
    if kind not in KINDS or not models or (kind == "model" and len(models) != 1):
        raise ConfigError(f"Expected a saved package or one saved model, got the kind {kind!r}")
    for model in models:
        if model["sha256"] not in schemas:
            raise ConfigError(f"{_who(entry, model)} has no schema: {model['sha256']}")
    chosen, compute = _profile(project, profile)
    if request_id is not None and (not isinstance(request_id, str) or not request_id.strip()):
        raise ConfigError(f"expected a nonempty request_id, got {request_id!r}")
    outputs = schemas[models[0]["sha256"]]["outputs"]
    # A join gives one number for each row.
    problem = "regression" if kind == "package" else outputs["problem"]
    scale = outputs.get("scale") or "original"
    # A package checks each of its models when it opens. One model alone is checked here.
    if kind == "model" and problem == "regression" and scale != "original":
        raise ConfigError(
            f"{_who(entry, models[0])} predicts on the scale {scale!r}, and a leaderboard "
            "measures numbers in their own units"
        )
    board = _board(project, problem, score_on, files)
    _check_columns(entry, schemas, board)

    registry = project.registry
    context = _each_once(entry, schemas, _context)
    dataset = DatasetSpec(
        source="parquet",
        uri=Path(board.uri),
        key=board.key,
        features=_each_once(entry, schemas, _inputs),
        context=(),
        label_condition=None,
        horizon_days=0,
        train_period=None,
        test_period=board.test,
        split_method="source" if board.validation else "none",
        time_col=None,
        validation_start=None,
        inference_context=context,
        label_kind=problem_type(problem).target_kind,
        validation_condition=board.validation,
        label_definition=board.label,
        label_dtype=board.label_dtype,
    )
    if kind == "package":
        saved = {key: entry[key] for key in ("name", "version", "sha256")}
        pipeline = PipelineSpec(ComponentSpec("package", saved), inference_context=context)
    else:
        # The classes stay in the model, as for a config whose label is a definition.
        saved = {key: models[0][key] for key in ("project", "run", "sha256")}
        pipeline = PipelineSpec(ComponentSpec("model", saved), inference_context=context)
    components = {
        "task": registry.lookup("task", "evaluate"),
        "pipeline.estimator.name": Entry("entry", kind),
    }
    metrics = []
    # In the order of the leaderboard, because the fingerprint of the evaluation reads them so.
    for index, name in enumerate(board.metrics):
        found = registry.lookup("evaluation", name)
        components[f"evaluation.metrics.{index}.name"] = found
        metrics.append(ComponentSpec(found.name, found.validate({})))
    primary = components["evaluation.metrics.0.name"]
    request = ResolvedRequest(
        request_id=request_id or str(uuid4()),
        project_name=project.marker.project_name,
        model_name=entry["name"],
        profile=chosen,
        backend=compute.backend,
        resources=compute.model_dump(exclude={"backend"}, exclude_none=True),
        components_package=registry.package,
        problem=problem,
        dataset=dataset,
        pipeline=pipeline,
        trainer=TrainerSpec(
            seed=0,
            optimize=board.primary,
            direction=primary.options["direction"],
            tie_break=board.tie_break,
            device=getattr(compute, "device", None) or "cpu",
        ),
        evaluation=tuple(metrics),
        options=_board_outputs(TaskOptions(score_on=score_on), "evaluate"),
        task="evaluate",
        board=board,
    )
    return Resolution(
        request,
        {},
        {},
        components,
        Leaderboard(name=board.name, enabled=True),
        metric_definitions(request.evaluation, registry),
    )

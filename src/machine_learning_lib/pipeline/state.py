"""Pipeline metadata and private model-state paths for ordered, fitted stages."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

from ..contracts import FittedStage, LearnedPostprocessor
from ..types import (
    ComponentSpec,
    FeatureSchema,
    ModelReader,
    ModelWriter,
    PipelineSpec,
    PredictionSchema,
    PreprocessorSpec,
)
from .base import PIPELINE_VERSION, BasePipeline
from .compatibility import estimator_path
from .composition import archive_recipe
from .factory import components


@dataclass(frozen=True)
class StageReader:
    reader: ModelReader
    key: str

    def read_bytes(self, name: str) -> bytes:
        return self.reader.read_bytes(f"{self.key}/{name}")


@dataclass(frozen=True)
class StageWriter:
    writer: ModelWriter
    key: str

    def write_bytes(self, name: str, data: bytes) -> None:
        self.writer.write_bytes(f"{self.key}/{name}", data)


@dataclass(frozen=True)
class _CorrectionWriter:
    """Bind the corrected pipeline to the exact serialized forecasts and correction."""

    writer: ModelWriter
    digests: dict[str, str]

    def write_bytes(self, name: str, data: bytes) -> None:
        self.writer.write_bytes(name, data)
        self.digests[name] = sha256(data).hexdigest()


def _stages(model: BasePipeline):
    yield "estimator", model.estimator
    for i, group in enumerate(model.preprocessors):
        for j, step in enumerate(group.steps):
            yield f"preprocessors/{i}/{j}", step
    if model.calibrator is not None:
        yield "calibration", model.calibrator
    for i, step in enumerate(model.postprocessors):
        yield f"postprocessors/{i}", step


def _identities(spec, classes):
    result = {}
    for key, kind, item in components(spec):
        cls = classes[key]
        version = (
            cls.capabilities.serializer_version
            if kind == "estimator"
            else getattr(cls, "serializer_version", None)
        )
        result[key] = {
            "kind": kind,
            "name": item.name,
            "module": cls.__module__,
            "qualname": cls.__qualname__,
            "version": version,
        }
    return result


def _consumer_symbols(identities):
    symbols = []
    for entry in identities.values():
        if not entry["module"].startswith("machine_learning_lib."):
            symbol = {key: entry[key] for key in ("kind", "name", "module", "qualname")}
            if symbol not in symbols:
                symbols.append(symbol)
    return symbols


def archive_metadata(model: BasePipeline) -> dict:
    identities = _identities(model.spec, {k: type(v) for k, v in _stages(model)})
    return {
        "schema": model.schema,
        "codec": "pipeline",
        "codec_version": PIPELINE_VERSION,
        "components": _consumer_symbols(identities),
    }


def save_pipeline(model: BasePipeline, writer: ModelWriter) -> None:
    stages = dict(_stages(model))
    state = {
        "version": PIPELINE_VERSION,
        "problem": model.problem,
        "schema": model.schema,
        "recipe": asdict(archive_recipe(model.spec, model.postprocessors)),
        "components": _identities(model.spec, {k: type(v) for k, v in stages.items()}),
    }
    fitted = writer
    if any(isinstance(step, LearnedPostprocessor) for step in model.postprocessors):
        state["correction_digests"] = {}
        fitted = _CorrectionWriter(writer, state["correction_digests"])
    model.estimator.save(fitted)
    for key, stage in stages.items():
        if isinstance(stage, FittedStage):
            stage.save(StageWriter(fitted, key))
    writer.write_bytes("pipeline.json", json.dumps(state, allow_nan=False).encode())


def read_state(reader: ModelReader):
    state = json.loads(reader.read_bytes("pipeline.json"))
    manifest = getattr(reader, "manifest", None)
    if manifest is not None:
        expected = "binary" if state["version"] == 1 else "pipeline"
        if manifest["codec"] != expected or manifest["codec_version"] != state["version"]:
            raise ValueError("Archive codec disagrees with fitted pipeline")
        schema = json.loads(reader.read_bytes("schema.json"))
        if state["version"] == 1:
            if schema.get("names") != state["features"] or "positive_class" not in schema:
                raise ValueError("Archive schema disagrees with legacy pipeline")
            state["legacy_positive_class"] = schema["positive_class"]
        elif schema != state["schema"]:
            raise ValueError("Archive schema disagrees with fitted pipeline")
    if state["version"] == 1:
        state["problem"] = "binary"
        steps = state["postprocessors"]
        return state, PipelineSpec(
            ComponentSpec(state["estimator"]["name"], state["estimator"]["parameters"]),
            tuple(ComponentSpec(step["name"], step["parameters"]) for step in steps),
        )
    if state["version"] != PIPELINE_VERSION:
        raise ValueError("Unsupported pipeline version")
    if (
        not isinstance(state.get("problem"), str)
        or state["problem"] != state["schema"]["outputs"]["problem"]
    ):
        raise ValueError("Missing or inconsistent pipeline problem")
    recipe = state["recipe"]
    groups = tuple(
        PreprocessorSpec(tuple(group["columns"]), tuple(ComponentSpec(**s) for s in group["steps"]))
        for group in recipe["preprocessors"]
    )
    calibration = recipe["calibration"]
    return state, PipelineSpec(
        estimator=ComponentSpec(**recipe["estimator"]),
        preprocessors=groups,
        postprocessors=tuple(ComponentSpec(**step) for step in recipe["postprocessors"]),
        calibration=ComponentSpec(**calibration) if calibration else None,
        inference_context=tuple(recipe["inference_context"]),
        classes=tuple(recipe["classes"]),
        positive_class=recipe["positive_class"],
        units=recipe["units"],
        scale=recipe["scale"],
    )


def verify_components(state, spec, classes, reader):
    identities = _identities(spec, classes)
    if state["version"] == 1:
        for saved, resolved in zip(
            [state["estimator"], *state["postprocessors"]],
            identities.values(),
            strict=True,
        ):
            original = saved["implementation"]
            if (
                saved["name"] == "logistic_regression"
                and original == "machine_learning_lib.sklearn.LogisticRegression"
            ):
                original = "machine_learning_lib.pipeline.estimators.sklearn.logistic_regression.LogisticRegression"
            if original != f"{resolved['module']}.{resolved['qualname']}":
                raise ValueError(f"Unexpected implementation for {saved['name']}")
    elif identities != state["components"]:
        saved = state["components"]
        old = saved.get("estimator", {})
        path = f"{old.get('module')}.{old.get('qualname')}"
        migrated = estimator_path(spec.estimator.name, state["problem"], path)
        module, _, qualname = migrated.rpartition(".")
        expected = {**old, "module": module, "qualname": qualname}
        if (
            old.get("version") != 1
            or path == migrated
            or identities != {**saved, "estimator": expected}
        ):
            raise ValueError("Unexpected implementation or serializer version")
    manifest = getattr(reader, "manifest", None)
    # Older custom corrections predate the optional binding. For a verified archive,
    # reuse its already checked digests instead of reading large model files twice.
    for name, expected in state.get("correction_digests", {}).items():
        actual_digest = (
            manifest["files"][name]["sha256"]
            if manifest is not None
            else sha256(reader.read_bytes(name)).hexdigest()
        )
        if actual_digest != expected:
            raise ValueError(f"Correction state digest mismatch: {name}")
    if manifest is not None:
        actual = [
            {k: v for k, v in s.items() if k != "package_sha256"} for s in manifest["components"]
        ]
        if actual != _consumer_symbols(identities):
            raise ValueError("Unexpected inference components in archive")


def restore_schema(model, state):
    if state["version"] == 1:
        names = tuple(state["features"])
        model._columns.schema = FeatureSchema(
            names,
            dict.fromkeys(names, "numeric"),
            names,
            {k: k for k in names},
            generated_types=dict.fromkeys(names, "numeric"),
        )
        model.output_schema = PredictionSchema(
            "binary",
            model.fields,
            tuple(getattr(model.estimator, "_class_mapping", ())),
            getattr(model.estimator, "_positive_class", 1),
        )
        if (
            "legacy_positive_class" in state
            and state["legacy_positive_class"] != model.output_schema.positive_class
        ):
            raise ValueError("Archive positive class disagrees with legacy estimator")
        model.estimator.check_schema(model.input_schema, model.output_schema)
        for step in model.postprocessors:
            step.bind_output(model.output_schema)
        return
    schema = state["schema"]
    raw, output = schema["inputs"], schema["outputs"]
    model._columns.schema = FeatureSchema(
        tuple(raw["names"]),
        raw["logical_types"],
        tuple(raw["generated_names"]),
        raw["source_columns"],
        {k: tuple(v) for k, v in raw["vocabularies"].items()},
        raw["generated_types"],
    )
    model.output_schema = PredictionSchema(
        **{**output, "classes": tuple(output["classes"]), "fields": tuple(output["fields"])}
    )
    if (
        tuple(schema["inference_context"]) != model.spec.inference_context
        or model.output_schema.fields != model.fields
        or model.output_schema.calibrated != (model.calibrator is not None)
        or model.output_schema.units != model.spec.units
        or model.output_schema.scale != model.spec.scale
        or (model.spec.classes and model.spec.classes != model.output_schema.classes)
    ):
        raise ValueError("Inconsistent pipeline schema")
    model.estimator.check_schema(model.input_schema, model.output_schema)
    for step in model.postprocessors:
        step.bind_output(model.output_schema)

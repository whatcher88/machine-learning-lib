"""Local task worker. Runs inside the exact installed environment outside the checkout."""

import json
import sys
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from ..artifacts import read_wheel, verify_archive
from ..config import open_project
from ..runtime import assert_runtime
from .exchange import write_result
from .execution import archive_model, execute_task
from .planning import bind_board, task_dataset


def _validate_source(schema, request):
    outputs = schema["outputs"]
    recipe = request.pipeline
    positive = recipe.positive_class
    if request.problem == "binary" and positive is None:
        positive = 1
    if (
        outputs["problem"] != request.problem
        or outputs.get("positive_class") != positive
        or (recipe.classes and tuple(outputs["classes"]) != recipe.classes)
        or outputs.get("units") != recipe.units
        or outputs.get("scale") != recipe.scale
        or tuple(schema["inputs"]["names"]) != request.dataset.features
        or tuple(schema["inference_context"]) != recipe.inference_context
    ):
        raise ValueError("Frozen model schema does not match the evaluation recipe")


def _execute(work: Path, control) -> None:
    inputs = json.loads((work / "input.json").read_text())
    project = open_project(inputs["project"])
    lock = (work / "environment.lock").read_bytes()
    wheel = None
    if filename := inputs.get("wheel"):
        wheel = read_wheel(filename, (work / filename).read_bytes(), project.registry.package)
    assert_runtime(lock, wheel)
    if inputs["action"] == "components":
        entries = [
            {
                "kind": e.kind,
                "name": e.name,
                "path": e.path,
                "builtin": e.builtin,
                **(
                    {"problems": sorted(e.capabilities.problems), "family": e.options.get("family")}
                    if e.kind == "estimator"
                    else {}
                ),
            }
            for e in project.registry.components(inputs["kind"])
        ]
        (work / "plan.json").write_text(json.dumps(entries))
        return

    replay = inputs.get("replay")
    entry, models = inputs.get("entry"), {}
    if entry:
        from .entries import model_schemas, staged

        # Checked before anything else touches them. An entry has no config to plan from.
        models = staged(work, entry)
        resolution = project.entry_plan(
            entry,
            model_schemas(models),
            score_on=inputs["score_on"],
            profile=inputs["profile"],
            request_id=inputs["request_id"],
            files=inputs["files"],
        )
    elif replay:
        resolution = project.replay_plan(
            replay["plan"],
            package_digest=wheel.sha256 if wheel else None,
            request_id=inputs["request_id"],
            segments=replay["segments"],
        )
    else:
        resolution = project.plan(
            inputs["model"],
            task=inputs["task"],
            profile=inputs["profile"],
            request_id=inputs["request_id"],
            files=inputs["files"],
        )
    request = resolution.request
    source = None
    if request.task == "evaluate" and not entry:
        source = verify_archive(
            (work / "source.tar.gz").read_bytes(), trusted_sha256=inputs["source_sha256"]
        )
        _validate_source(json.loads(source.read_bytes("schema.json")), request)
    frame = pd_frame(work) if inputs["frame"] else None
    dataset = task_dataset(project, request, frame, replay)
    plan = resolution.execution_plan(dataset, package_digest=wheel.sha256 if wheel else None)
    if replay:
        original = replay["plan"]
        if original["snapshot"] != plan["snapshot"]:
            raise ValueError("The source snapshot changed since training")
        if original["fingerprints"]["scoring"] != plan["fingerprints"]["scoring"]:
            raise ValueError("The original scoring population or metric policy changed")
        plan["source_run_id"] = replay["run_id"]
        plan["frozen_scoring"] = replay["scoring"]
    plan.update(inputs["metadata"])
    if inputs["dataset_uri"]:
        plan["dataset_uri"] = inputs["dataset_uri"]
    if inputs["board_uri"]:
        plan["board_uri"] = inputs["board_uri"]
    bind_board(project, resolution, plan, frame, inputs["log_to_leaderboard"], inputs["files"])
    plan["runtime_digest"] = sha256(lock).hexdigest()
    plan["package_versions"] = {k: v["version"] for k, v in json.loads(lock)["packages"].items()}
    if request.backend == "sagemaker":
        from .cloud.images import bind_image

        if frame is not None:
            raise ValueError("SageMaker requires an immutable snapshot, not an in-memory frame")
        bind_image(project, plan)
    plan["sources"] = {k: str(v) for k, v in resolution.sources.items()}
    plan["parent_digests"] = {str(k): v for k, v in resolution.parent_digests.items()}
    if inputs["source_sha256"]:
        plan["source_sha256"] = inputs["source_sha256"]
    if entry:
        plan["entry"] = entry
    plan["fingerprints"]["run"] = sha256(
        json.dumps(
            [
                plan["fingerprints"]["run"],
                plan["runtime_digest"],
                plan.get("source_sha256"),
                plan.get("source_run_id"),
                plan["leaderboard"],
                plan["log_to_leaderboard"],
                plan.get("ranking_reference"),
                inputs["metadata"],
                *([plan["cloud"], plan.get("tracking")] if "cloud" in plan else []),
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    (work / "plan.json").write_text(json.dumps(plan, allow_nan=False))
    if inputs["action"] == "validate":
        return

    if request.backend == "sagemaker":
        print("cloud", file=control, flush=True)
        return

    # The parent owns the store and acknowledges the reservation before any fit.
    print("planned", file=control, flush=True)
    if sys.stdin.readline().strip() != "execute":
        return
    with ExitStack() as stack:
        predictor = None
        if source is not None:
            from ..runtime import load_verified

            predictor = stack.enter_context(
                load_verified(
                    source,
                    isolated=True,
                    cache_dir=Path(inputs["cache_dir"]),
                )
            )
        if entry:
            from .entries import open_entry

            predictor = stack.enter_context(
                open_entry(entry, models, cache_dir=Path(inputs["cache_dir"]))
            )
        result, evidence = execute_task(
            project,
            request,
            dataset,
            plan,
            predictor=predictor,
            frozen_scoring=replay["scoring"] if replay else None,
        )
        if replay:
            if result.metrics != replay["metrics"]:
                raise ValueError("Report replay changed the original score")
            result = replace(
                result, diagnostics={**result.diagnostics, "source_run_id": replay["run_id"]}
            )
        if inputs["source_sha256"]:
            result = replace(
                result, diagnostics={**result.diagnostics, "source_sha256": inputs["source_sha256"]}
            )
        if entry:
            result = replace(result, diagnostics={**result.diagnostics, "entry": entry})
        if result.model is not None:
            data = archive_model(result.model, request, wheel, lock)
            (work / "model.tar.gz").write_bytes(data)
        write_result(work, result)
        (work / "evidence.json").write_text(json.dumps(evidence))


def pd_frame(work):
    import pandas as pd

    return pd.read_parquet(work / "input.parquet")


def main():
    work = Path.cwd()
    control = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            _execute(work, control)
        except Exception as exc:
            (work / "error.json").write_text(
                json.dumps({"type": type(exc).__name__, "message": str(exc)})
            )
            raise


if __name__ == "__main__":
    main()

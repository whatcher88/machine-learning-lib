"""Local task worker. Runs inside the exact installed environment outside the checkout."""

import json
import sys
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from ..artifacts import ArchiveWriter, read_wheel, verify_archive
from ..config import open_project
from ..data import load_dataset
from ..pipeline import archive_metadata
from ..runtime import assert_runtime
from ..tasks import LocalTaskContext, run_task
from .exchange import write_result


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
    if replay:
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
        )
    request = resolution.request
    if request.backend != "local" and inputs["action"] == "run":
        raise ValueError(f"Unsupported execution backend {request.backend!r} for a local run")
    if inputs["action"] == "run" and project.marker.tracking and project.marker.tracking.required:
        raise ValueError("This local backend cannot satisfy required W&B tracking")
    if (
        inputs["action"] == "run"
        and resolution.leaderboard
        and resolution.leaderboard.enabled
        and not inputs["no_leaderboard"]
    ):
        raise ValueError(
            "Leaderboard publication requires Milestone 3. Use --no-leaderboard for a local run."
        )
    if inputs["no_leaderboard"]:
        resolution = replace(resolution, leaderboard=None)
    source = None
    if request.task == "evaluate":
        source = verify_archive(
            (work / "source.tar.gz").read_bytes(), trusted_sha256=inputs["source_sha256"]
        )
        _validate_source(json.loads(source.read_bytes("schema.json")), request)
    policy = request.trainer
    frame = pd_frame(work) if inputs["frame"] else None
    dataset = load_dataset(
        request.dataset,
        registry=project.registry,
        frame=frame,
        cv=request.options.parameters if request.task == "cross_validation" else None,
        gap_days=policy.gap_days,
        inner_validation_days=policy.inner_validation_days,
        correction_days=policy.correction_days,
        calibration_days=policy.calibration_days,
        train_filters=policy.train_filters,
        score_only=request.options.score_on if request.task == "evaluate" else None,
        replay=replay["plan"]["partitions"] if replay else None,
    )
    plan = resolution.execution_plan(dataset, package_digest=wheel.sha256 if wheel else None)
    if replay:
        original = replay["plan"]
        if original["snapshot"] != plan["snapshot"]:
            raise ValueError("The source snapshot changed since training")
        if original["fingerprints"]["scoring"] != plan["fingerprints"]["scoring"]:
            raise ValueError("The original scoring population or metric policy changed")
        plan["source_run_id"] = replay["run_id"]
        plan["frozen_scoring"] = replay["scoring"]
    plan["runtime_digest"] = sha256(lock).hexdigest()
    plan["sources"] = {k: str(v) for k, v in resolution.sources.items()}
    plan["parent_digests"] = {str(k): v for k, v in resolution.parent_digests.items()}
    if inputs["source_sha256"]:
        plan["source_sha256"] = inputs["source_sha256"]
    plan["fingerprints"]["run"] = sha256(
        json.dumps(
            [
                plan["fingerprints"]["run"],
                plan["runtime_digest"],
                plan.get("source_sha256"),
                plan.get("source_run_id"),
                plan["leaderboard"],
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    (work / "plan.json").write_text(json.dumps(plan, allow_nan=False))
    if inputs["action"] == "validate":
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
        result = run_task(
            LocalTaskContext(
                project,
                request,
                dataset,
                predictor=predictor,
                frozen_scoring=replay["scoring"] if replay else None,
            )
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
        if result.model is not None:
            writer = ArchiveWriter()
            result.model.save(writer)
            data = writer.finish(
                components_package=request.components_package,
                wheel=wheel,
                environment_lock=lock,
                **archive_metadata(result.model),
            )
            (work / "model.tar.gz").write_bytes(data)
        write_result(work, result)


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

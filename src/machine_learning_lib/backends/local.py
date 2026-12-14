"""Plan inside the installed consumer environment and persist only in the parent."""

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import TypeAdapter

from ..artifacts import build_wheel, verify_archive
from ..config import ConfigError, Project
from ..runtime import default_cache_dir, environment_lock, prepare_environment
from ..runtime.predictor import _consumer
from ..types import ResolvedRequest
from .exchange import read_result


def _finish(process, work):
    code = process.wait()
    if code:
        error = work / "error.json"
        if error.exists():
            info = json.loads(error.read_text())
            raise ConfigError(f"{info['type']}: {info['message']}")
        raise RuntimeError(
            f"Local worker exited with {code}: {(work / 'worker.log').read_text()[-2000:]}"
        )


@contextmanager
def _worker(python, work):
    with (
        (work / "worker.log").open("wb") as log,
        subprocess.Popen(
            [str(python), "-I", "-B", "-m", "machine_learning_lib.backends.worker"],
            cwd=work,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        ) as process,
    ):
        try:
            yield process
        finally:
            if not process.stdin.closed:
                process.stdin.close()
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def dispatch(
    project: Project,
    action: str,
    model: str | None = None,
    *,
    task="train",
    profile=None,
    request_id=None,
    retry_failed=False,
    kind=None,
    source=None,
    replay=None,
    frame=None,
    cache_dir=None,
    log_to_leaderboard=None,
):
    if action not in ("components", "validate", "run"):
        raise ValueError(f"Invalid action {action}")
    if retry_failed and request_id is None:
        raise ValueError("A retry requires a request ID")
    if log_to_leaderboard is True:
        raise ValueError("Leaderboard publication requires Milestone 3")
    if action != "components" and (task == "evaluate") != (source is not None):
        raise ValueError("Only evaluate accepts and requires a source model")
    cache = Path(cache_dir or default_cache_dir()).expanduser().resolve()
    if replay is not None:
        wheel = _consumer(source)
        lock = source.read_bytes("environment.lock")
    else:
        extras = project.model_extras(model) if action != "components" else ()
        wheel = build_wheel(
            project.root,
            project.registry.package,
            cache_dir=cache / "wheels",
            templates_dir=project.templates,
        )
        lock = environment_lock(wheel, extras=extras)
    python = prepare_environment(lock, wheel, cache_dir=cache)
    with TemporaryDirectory(prefix="ml-task-") as directory:
        work = Path(directory)
        if wheel is not None:
            (work / wheel.filename).write_bytes(wheel.data)
        if source is not None:
            (work / "source.tar.gz").write_bytes(source.data)
        if frame is not None:
            frame.to_parquet(work / "input.parquet", index=True)
        if request_id is None:
            request_id = str(uuid4()) if action == "run" else "preview"
        inputs = {
            "action": action,
            "kind": kind,
            "project": str(project.root),
            "model": model,
            "task": task,
            "profile": profile,
            "request_id": request_id,
            "cache_dir": str(cache),
            "frame": frame is not None,
            "wheel": wheel.filename if wheel else None,
            "no_leaderboard": log_to_leaderboard is False,
            "source_sha256": source.sha256 if source is not None else None,
            "replay": replay,
        }
        (work / "input.json").write_text(json.dumps(inputs))
        (work / "environment.lock").write_bytes(lock)
        with _worker(python, work) as process:
            if action != "run":
                _finish(process, work)
                return json.loads((work / "plan.json").read_text())
            if process.stdout.readline().strip() != "planned":
                _finish(process, work)
                raise RuntimeError("Local worker exited before planning")
            payload = (work / "plan.json").read_text()
            plan = json.loads(payload)
            request = TypeAdapter(ResolvedRequest).validate_json(payload, strict=True)
            from ..results import ResultStore

            store = ResultStore(project.results_path, project.marker.project_name)
            if retry_failed:
                run_id, acquired = store.reserve(request, plan, retry_failed=True)
            else:
                run_id, acquired = store.reserve(request, plan)
            if not acquired:
                return store.get_run(run_id)
            try:
                process.stdin.write("execute\n")
                process.stdin.close()
                _finish(process, work)
                result = read_result(work)
                archive = None
                if request.task == "train":
                    archive = (work / "model.tar.gz").read_bytes()
                    _check_output(archive, wheel, lock)
                return store.persist(run_id, request, result, archive=archive, plan=plan)
            except BaseException as exc:
                store.fail(run_id, str(exc))
                raise


def _check_output(archive, wheel, lock):
    from hashlib import sha256

    verified = verify_archive(archive, trusted_sha256=sha256(archive).hexdigest())
    if verified.read_bytes("environment.lock") != lock:
        raise ValueError("Worker used a different runtime")
    if verified.manifest["wheel"] != (wheel.descriptor() if wheel else None):
        raise ValueError("Worker used a different consumer wheel")

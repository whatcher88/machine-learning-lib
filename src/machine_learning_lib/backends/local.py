"""Plan inside the installed consumer environment and persist only in the parent."""

import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import TypeAdapter

from ..artifacts import build_wheel, verify_archive
from ..config import ConfigError, Project
from ..config._yaml import read_yaml
from ..data.parquet import cached_file
from ..registry import Registry
from ..results import ResultStore
from ..results._experiments import bind
from ..results._ranking import preview
from ..runtime import default_cache_dir, environment_lock, prepare_environment
from ..runtime.predictor import _consumer
from ..tracking import start
from ..types import ResolvedRequest
from .entries import SavedEntry, stage
from .exchange import read_result
from .publication import publish_saved, tracker_for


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


def _download(project, model, replay, cache):
    """Fetch S3 sources here, because the worker environment has no AWS client."""
    if replay is not None:
        uris = [replay["plan"].get("dataset_uri"), replay["plan"].get("board_uri")]
    else:
        uris = [project.s3_source(model), project.board_uri(model)]
        reference = project.reference(model)
        if reference and (project.templates / f"{reference}.yaml").is_file():
            uris.append(project.s3_source(reference))
    files = {uri: str(cached_file(uri, cache_dir=cache)) for uri in uris if uri}
    return uris[0], uris[1], files


def _download_entry(project, cache):
    """Fetch what an entry reads from S3: the dataset of the folder's leaderboard.

    The source of the reference config comes too, because the worker plans that config.
    An entry has no config of its own to read them from.
    """
    board = project.blocks()
    uri = board.dataset.source.uri if board else None
    uri = uri if uri and uri.startswith("s3://") else None
    uris = [uri]
    reference = read_yaml(project.board_file)[0].get("reference") if board else None
    if reference and (project.templates / f"{reference}.yaml").is_file():
        uris.append(project.s3_source(reference))
    wanted = [found for found in dict.fromkeys(uris) if found]
    files = {found: str(cached_file(found, cache_dir=cache)) for found in wanted}
    return uri, uri, files


def _check_dataset(store, trained, plan):
    """Refuse to score a model on other prepared rows than those of its own run."""
    if plan["snapshot"] not in {store.get_plan(run_id)["snapshot"] for run_id in trained}:
        raise ConfigError(
            f"The config now names another dataset than run {trained[0]}. "
            f"Evaluate it with --source-run-id {trained[0]}"
        )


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
    trained=(),
    replay=None,
    frame=None,
    cache_dir=None,
    log_to_leaderboard=None,
    metadata=None,
    experiment_options=None,
    tracker=None,
    entry: SavedEntry | None = None,
    score_on="test",
):
    """Run a config, or with entry a saved package or one saved model that has no config."""
    if action not in ("components", "validate", "run"):
        raise ValueError(f"Invalid action {action}")
    if retry_failed and request_id is None:
        raise ValueError("A retry requires a request ID")
    options = {k: v for k, v in (experiment_options or {}).items() if v is not None}
    metadata = {k: v for k, v in (metadata or {}).items() if v is not None}
    metadata.setdefault("agent", os.environ.get("ML_AGENT", "local"))
    if any(not isinstance(v, str) or not v.strip() for v in metadata.values()):
        raise ConfigError("Run metadata must contain nonempty strings")
    store = ResultStore(project.results_path, project.marker.project_name)
    given = source is not None or entry is not None
    if action != "components" and (task == "evaluate") != given:
        raise ValueError("Only evaluate accepts and requires a source model")
    cache = Path(cache_dir or default_cache_dir()).expanduser().resolve()
    dataset_uri, board_uri, files = None, None, {}
    if entry is not None:
        dataset_uri, board_uri, files = _download_entry(project, cache)
    elif action != "components":
        dataset_uri, board_uri, files = _download(project, model, replay, cache)
    if replay is not None:
        for key, uri in (("dataset", dataset_uri), ("board", board_uri)):
            if uri:
                section = {**replay["plan"][key], "uri": files[uri]}
                replay = {**replay, "plan": {**replay["plan"], key: section}}
        wheel = _consumer(source)
        lock = source.read_bytes("environment.lock")
    else:
        # Every model of an entry opens in its own environment, so it adds no extras here.
        planned = action != "components" and entry is None
        extras = project.model_extras(model, files) if planned else ()
        if action != "components":
            for found in Registry().components("task"):
                if found.name == task and found.options.get("dependency"):
                    extras = (*extras, found.options["dependency"])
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
        if entry is not None:
            stage(work, entry)
        if frame is not None:
            frame.to_parquet(work / "input.parquet", index=True)
        root = project.root
        if replay is not None:
            # The library that trained the model reads these settings. It may be an older one.
            root = work / "project"
            root.mkdir()
            (root / "mlproject.yaml").write_text(project.settings())
        if request_id is None:
            request_id = str(uuid4()) if action == "run" else "preview"
        inputs = {
            "action": action,
            "kind": kind,
            "project": str(root),
            "model": model,
            "task": task,
            "profile": profile,
            "request_id": request_id,
            "dataset_uri": dataset_uri,
            "board_uri": board_uri,
            "files": files,
            "cache_dir": str(cache),
            "frame": frame is not None,
            "wheel": wheel.filename if wheel else None,
            "log_to_leaderboard": log_to_leaderboard,
            "metadata": metadata,
            "source_sha256": source.sha256 if source is not None else None,
            "replay": replay,
            "entry": entry.description if entry is not None else None,
            "score_on": score_on,
        }
        (work / "input.json").write_text(json.dumps(inputs))
        (work / "environment.lock").write_bytes(lock)
        with _worker(python, work) as process:
            if action != "run":
                _finish(process, work)
                if action == "components":
                    return json.loads((work / "plan.json").read_text())
                state = "preview"
            else:
                state = process.stdout.readline().strip()
                if state != "planned":
                    _finish(process, work)
                    if state != "cloud":
                        raise RuntimeError("Local worker exited before planning")
            payload = (work / "plan.json").read_text()
            plan = json.loads(payload)
            if trained and entry is None and project.is_prepared(model):
                _check_dataset(store, trained, plan)
            request = TypeAdapter(ResolvedRequest).validate_json(payload, strict=True)
            bind(store, request, plan, options)
            if state in {"preview", "cloud"}:
                preview(store, plan)
                if state == "preview":
                    return plan
                from .cloud.workflow import run_remote

                return run_remote(project, plan, store, retry_failed=retry_failed, tracker=tracker)
            tracker = tracker_for(project, tracker)
            if retry_failed:
                run_id, acquired = store.reserve(request, plan, retry_failed=True)
            else:
                run_id, acquired = store.reserve(request, plan)
            if not acquired:
                if tracker is not None:
                    publish_saved(project, store, tracker, run_id)
                return store.get_run(run_id)
            try:
                if tracker is not None:
                    start(store, tracker, run_id)
                process.stdin.write("execute\n")
                process.stdin.close()
                _finish(process, work)
                result = read_result(work)
                archive = None
                if request.task == "train":
                    archive = (work / "model.tar.gz").read_bytes()
                    _check_output(archive, wheel, lock)
                saved = store.persist(
                    run_id,
                    request,
                    result,
                    archive=archive,
                    plan=plan,
                    scoring_fingerprints=tuple(json.loads((work / "evidence.json").read_text())),
                )
            except BaseException as exc:
                store.fail(run_id, str(exc))
                if tracker is not None:
                    try:
                        publish_saved(project, store, tracker, run_id)
                    except Exception as tracking_error:  # noqa: BLE001 - preserve the original fit error
                        exc.add_note(str(tracking_error))
                raise
            if tracker is not None:
                publish_saved(project, store, tracker, run_id)
            return saved


def _check_output(archive, wheel, lock):
    from hashlib import sha256

    verified = verify_archive(archive, trusted_sha256=sha256(archive).hexdigest())
    if verified.read_bytes("environment.lock") != lock:
        raise ValueError("Worker used a different runtime")
    if verified.manifest["wheel"] != (wheel.descriptor() if wheel else None):
        raise ValueError("Worker used a different consumer wheel")

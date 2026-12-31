"""Run a staged training request inside its preinstalled consumer environment."""

import json
from collections.abc import Callable
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from ...artifacts import ConsumerWheel
from ...config import Project
from ...config._schema import Marker
from ...ranking import scoring_fingerprint
from ...registry import Registry
from ...results import ResultStore
from ...results._tables import digest
from ...runtime import assert_runtime
from ..execution import archive_model, execute_task
from ..planning import task_dataset
from .images import ImageReceipt, catalog
from .request import TrainingRequest


def board_file(plan: dict, snapshot: Path, fetch: Callable[[str], Path]) -> Path | None:
    """Return the file with the rows of the leaderboard of a job, or None without one."""
    board = plan.get("board")
    if not board:
        return None
    # Planning resolves one file to one path, so an equal path is the file of the config.
    if board["uri"] == plan["dataset"]["uri"]:
        return snapshot
    if uri := plan.get("board_uri"):
        return fetch(uri)
    raise ValueError(
        "A SageMaker job reads the dataset of the leaderboard from S3, "
        "or from the rows of the config"
    )


def execute(
    job: TrainingRequest,
    plan: dict,
    snapshot: Path,
    *,
    image_uri: str,
    lock: bytes,
    wheel: ConsumerWheel | None,
    store: ResultStore,
    board: Path | None = None,
    on_start: Callable[[], None] | None = None,
):
    """Verify launcher evidence before fitting. The plan supplies all recipe fields.

    board is the local file of the rows of the leaderboard, as board_file finds it.
    on_start runs once the attempt is reserved and before any fit.
    """
    job.verify(plan)
    if image_uri != job.image_uri:
        raise ValueError("Unexpected training image identity")
    image = ImageReceipt.model_validate_json(json.dumps(plan["cloud"]))
    if job.runtime_digest != sha256(lock).hexdigest() or image.runtime_digest != job.runtime_digest:
        raise ValueError("Training runtime differs from image receipt")
    if (
        wheel.sha256 if wheel else None
    ) != job.package_digest or image.package_digest != job.package_digest:
        raise ValueError("Training wheel differs from image receipt")
    assert_runtime(lock, wheel)
    pins = {k: v["version"] for k, v in json.loads(lock)["packages"].items()}
    if pins != image.package_versions or pins != plan["package_versions"]:
        raise ValueError("Incompatible target package versions")
    package = plan["components_package"]
    marker = Marker.model_validate(
        {
            "project_name": job.project_name,
            "components": {"package": package} if package else None,
            "profiles": {plan["profile"]: {"backend": plan["backend"], **plan["resources"]}},
        }
    )
    project = Project(snapshot.parent, marker, Registry(package))
    if catalog(project.registry) != sorted((e.kind, e.name, e.path) for e in image.catalog):
        raise ValueError("Installed consumer catalog differs from image receipt")
    request = project.restore_request(plan, package_digest=job.package_digest)
    if request.dataset.source != "parquet" or not snapshot.is_file():
        raise ValueError("Expected one staged Parquet file")
    # Rebind only the file locations. Keep the original plan and request for the receipt.
    bound = replace(request, dataset=replace(request.dataset, uri=snapshot))
    if board is not None:
        bound = replace(bound, board=replace(bound.board, uri=str(board)))
    dataset = task_dataset(project, bound)
    if dataset.snapshot_digest != job.input_sha256:
        raise ValueError("Training snapshot differs from validated input")
    if digest(asdict(dataset.manifest)) != digest(plan["partitions"]):
        raise ValueError("Training partitions differ from the pinned plan")
    batch = dataset.scoring_data(request.options.score_on)
    if scoring_fingerprint(plan, batch) != plan["fingerprints"]["scoring"]:
        raise ValueError("Scoring evidence differs from validated input")
    run_id, acquired = store.reserve(request, plan, assigned=job.assignment)
    if not acquired:
        return store.get_run(run_id)
    try:
        if on_start is not None:
            on_start()
        result, evidence = execute_task(project, bound, dataset, plan)
        archive = (
            archive_model(result.model, request, wheel, lock) if result.model is not None else None
        )
        return store.persist(
            run_id, request, result, plan=plan, archive=archive, scoring_fingerprints=evidence
        )
    except BaseException as exc:
        store.fail(run_id, str(exc))
        raise

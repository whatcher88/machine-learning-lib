"""Machine-readable image and training-job operations."""

from pathlib import Path

from .. import api


def arguments(command, sub):
    if command == "image":
        sub.add_argument("operation", choices=("build", "push"))
        sub.add_argument("--profile", required=True)
        sub.add_argument("--target", type=Path, help="Reviewed target lock relative to project")
        sub.add_argument("--wheelhouse", type=Path)
    elif command == "job":
        sub.add_argument("operation", choices=("status", "wait", "cancel", "logs"))
        sub.add_argument("run_id")
        sub.add_argument("--profile")
        sub.add_argument("--timeout", type=float, help="Wait deadline in seconds")
        sub.add_argument("--start-time", type=int, help="Log start in epoch milliseconds")
    elif command == "submit":
        sub.add_argument(
            "--dry-run", action="store_true", help="Check AWS access without submitting"
        )


def execute(command, kwargs):
    if command == "submit":
        job = api.submit(**kwargs)
        if kwargs["dry_run"]:
            return job
        return {
            "run_id": job.run_id,
            "experiment_id": job.experiment_id,
            "job_name": job.job_name,
            "provider_job_id": job.provider_job_id,
            "attempt": job.attempt,
            "retry_of": job.retry_of,
        }
    operation = kwargs.pop("operation")
    if command == "image":
        if operation == "build":
            return api.build_image(**kwargs).model_dump(mode="json")
        if kwargs.pop("wheelhouse") is not None:
            raise ValueError("--wheelhouse applies only to build")
        return api.push_image(**kwargs).model_dump(mode="json")
    timeout = kwargs.pop("timeout")
    start = kwargs.pop("start_time")
    if timeout is not None and operation != "wait":
        raise ValueError("--timeout applies only to wait")
    if start is not None and operation != "logs":
        raise ValueError("--start-time applies only to logs")
    job = api.run_handle(**kwargs)
    if operation == "logs":
        return list(job.logs(start_time=start))
    if operation == "wait":
        status = job.wait(timeout=timeout)
    elif operation == "cancel":
        status = job.cancel()
    else:
        status = job.status()
    return {**status.model_dump(mode="json"), "experiment_id": job.experiment_id}

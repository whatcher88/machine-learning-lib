"""Resolve opaque model archives against an independent project or release record."""

import re
from hashlib import sha256
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..artifacts import verify_archive
from ..config import Project, open_project
from ..config.discovery import find_marker
from ..results import ResultStore


def result_store(project: Project) -> ResultStore:
    return ResultStore(project.results_path, project.marker.project_name)


def read_location(uri, *, root: Path, read_object=None) -> bytes:
    if isinstance(uri, Path):
        return (root / uri).read_bytes()
    url = urlsplit(uri)
    if not url.scheme:
        return (root / uri).read_bytes()
    if url.scheme == "file" and url.netloc in ("", "localhost") and not (url.query or url.fragment):
        return (root / unquote(url.path)).read_bytes()
    if url.scheme == "s3" and url.netloc and url.path.strip("/"):
        if read_object is not None:
            return read_object(uri)
        try:
            import boto3
        except ImportError as exc:
            raise ValueError("S3 reads require the optional boto3 adapter or read_object") from exc
        response = boto3.client("s3").get_object(Bucket=url.netloc, Key=unquote(url.path[1:]))
        with response["Body"] as stream:
            return stream.read()
    raise ValueError(f"Unsupported or invalid model URI {uri!r}")


def model_location(uri, project: Project):
    """Read ../folder/<run ID> as a run of the project in that folder."""
    if not isinstance(uri, str) or "/" not in uri or urlsplit(uri).scheme:
        return uri, project
    path = project.root / uri
    if path.suffix or path.exists() or not find_marker(path.parent):
        return uri, project
    return f"duckdb://results/{path.name}/model", open_project(path.parent)


def _recorded_digest(uri, project: Project, read_object) -> str | None:
    """Return the digest in the record that a SageMaker run saved next to its model.

    Loading a model runs its code, so trust only the bucket of the project's own jobs.
    """
    from ..backends.cloud.outputs import Completion

    run = r"s3://([^/]+)/(?:.+/)?projects/([^/]+)/runs/([^/]+)/model\.tar\.gz"
    match = re.fullmatch(run, str(uri))
    profiles = [p for p in project.marker.profiles.values() if p.backend == "sagemaker"]
    if not match or match[1] not in {urlsplit(p.s3_prefix).netloc for p in profiles}:
        return None
    path = uri.removesuffix("model.tar.gz") + "manifest.json"
    data = read_location(path, root=project.root, read_object=read_object)
    record = Completion.model_validate_json(data)
    record.check(match[2], match[3])
    return record.model.sha256 if record.model else None


def archive_digest(uri, project: Project, *, read_object=None) -> str:
    """The SHA-256 of the model that a file or an address holds now. Nothing is opened.

    A model that a SageMaker job of this project saved has its digest in the record next
    to it, so that model is not downloaded.
    """
    recorded = _recorded_digest(uri, project, read_object)
    if recorded:
        return recorded
    return sha256(read_location(uri, root=project.root, read_object=read_object)).hexdigest()


def resolve_archive(uri, project: Project, *, read_object=None):
    store = result_store(project)
    if isinstance(uri, str) and uri.startswith("duckdb:"):
        url = urlsplit(uri)
        parts = url.path.strip("/").split("/")
        if (
            url.netloc != "results"
            or len(parts) != 2
            or parts[1] != "model"
            or url.query
            or url.fragment
        ):
            raise ValueError("Expected duckdb://results/<run_id>/model")
        run_id = parts[0]
        trusted = store.trusted_digest(run_id)
        data = store.read_archive(run_id)
    else:
        data = read_location(uri, root=project.root, read_object=read_object)
        trusted = sha256(data).hexdigest()
        imported = project.results_path.exists() and store.is_trusted(trusted)
        if not imported and trusted != _recorded_digest(uri, project, read_object):
            raise ValueError("Archive has no trusted model digest in this project")
    return verify_archive(data, trusted_sha256=trusted)

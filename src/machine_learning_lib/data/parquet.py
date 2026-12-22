"""Read a Parquet folder from disk or S3, and download each S3 object only once."""

import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .sources import parquet_files, parquet_relation


def read_parquet(
    uri: str | Path, *, client=None, cache_dir: str | Path | None = None
) -> pd.DataFrame:
    """Return all rows of a folder or file as a DataFrame.

    Folder names such as month=202512 become columns. S3 objects are kept in the
    cache that all projects share, and only new or changed ones are downloaded.
    """
    import duckdb

    if str(uri).startswith("s3://"):
        files = _cached_objects(str(uri), client, cache_dir)
    else:
        files = parquet_files(Path(uri))
    relation, parameters = parquet_relation(files)
    with duckdb.connect() as db:
        return db.execute(f"SELECT * FROM {relation}", parameters).df()


def cached_file(uri: str, *, client=None, cache_dir: str | Path | None = None) -> Path:
    """Return the local copy of one Parquet file in S3, after downloading it if needed."""
    path = _cached_objects(uri, client, cache_dir)
    if not isinstance(path, Path):
        raise ValueError(f"Expected one Parquet file at {uri}, found a folder of {len(path)}")
    return path


def _cached_objects(uri: str, client, cache_dir) -> Path | list[Path]:
    from ..backends.cloud.s3._keys import location, relative
    from ..backends.cloud.s3.store import _error_code
    from ..runtime import default_cache_dir

    if client is None:
        try:
            import boto3
        except ImportError as exc:
            raise ImportError("Install machine-learning-lib[aws] to read from S3") from exc
        client = boto3.client("s3")
    bucket, prefix = location(uri)
    objects = _find(client, bucket, prefix)
    if not objects:
        raise FileNotFoundError(f"No Parquet files in {uri}")
    if unsafe := [key for key in objects if not relative(key)]:
        raise ValueError(f"Unsupported S3 key {unsafe[0]!r}")

    # The ETag is part of the path, so a cached file never changes while another project reads it.
    cache = Path(cache_dir or default_cache_dir()).expanduser().resolve() / "s3" / bucket
    files = {
        key: (cache / key).parent / etag.strip('"') / key.rsplit("/", 1)[-1]
        for key, (_, etag) in sorted(objects.items())
    }

    def download(key):
        size, etag = objects[key]
        target = files[key]
        if target.is_file() and target.stat().st_size == size:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        response = client.get_object(Bucket=bucket, Key=key, IfMatch=etag)
        with TemporaryDirectory(dir=target.parent) as work, closing(response["Body"]) as body:
            incoming = Path(work) / target.name
            with incoming.open("wb") as stream:
                shutil.copyfileobj(body, stream)
            incoming.replace(target)

    changed = f"{uri} changed while it was being read. Run the command again."
    with ThreadPoolExecutor(max_workers=8) as pool:
        try:
            list(pool.map(download, files))
        except Exception as exc:
            pool.shutdown(cancel_futures=True)
            if _error_code(exc) in {"PreconditionFailed", "412", "NoSuchKey", "404"}:
                raise ValueError(changed) from exc
            raise
    if _find(client, bucket, prefix) != objects:
        raise ValueError(changed)
    paths = list(files.values())
    return paths[0] if list(files) == [prefix.rstrip("/")] else paths


def _find(client, bucket: str, prefix: str) -> dict[str, tuple[int, str]]:
    """Return the size and ETag of each Parquet file in a folder, or of one exact key."""
    folder = _list(client, bucket, prefix)
    key = prefix.rstrip("/")
    return folder or {k: v for k, v in _list(client, bucket, key).items() if k == key}


def _list(client, bucket: str, prefix: str) -> dict[str, tuple[int, str]]:
    objects = {}
    request = {"Bucket": bucket, "Prefix": prefix}
    while True:
        page = client.list_objects_v2(**request)
        for entry in page.get("Contents", ()):
            if entry["Key"].endswith(".parquet"):
                objects[entry["Key"]] = (entry["Size"], entry["ETag"])
        if not page.get("IsTruncated"):
            return objects
        request["ContinuationToken"] = page["NextContinuationToken"]

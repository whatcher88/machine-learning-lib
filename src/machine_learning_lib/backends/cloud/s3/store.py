"""Create-once keys and immutable reads with an injected low-level S3 client."""

from base64 import b64decode, b64encode
from collections.abc import Iterator
from contextlib import closing
from hashlib import sha256

from ..objects import ObjectRef
from ._keys import location, relative


def _version(value: str | None) -> str:
    if not isinstance(value, str) or not value.strip() or value == "null":
        raise ValueError("Expected a non-null S3 version ID. Enable bucket versioning")
    return value


def _error_code(exc: Exception) -> str:
    """Read a ClientError without making botocore a core dependency."""
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return ""
    return response.get("Error", {}).get("Code") or str(
        response.get("ResponseMetadata", {}).get("HTTPStatusCode", "")
    )


class S3ArtifactStore:
    """Bound to one versioned bucket and literal prefix from a SageMaker profile.

    The caller supplies a regional client. The project must prevent deletion
    and unconditional overwrites of its published keys.
    """

    def __init__(self, client, *, s3_prefix: str):
        self._client = client
        self._bucket, self._root = location(s3_prefix)

    def uri(self, key: str) -> str:
        return f"s3://{self._bucket}/{self._key(key)}"

    def _key(self, key: str) -> str:
        if not relative(key):
            raise ValueError("Expected a relative artifact key")
        return self._root + key

    def put(self, key: str, data: bytes) -> str:
        """Retry a concurrent conditional operation, never an unconditional PUT."""
        name = self._key(key)
        checksum = b64encode(sha256(data).digest()).decode("ascii")
        for attempt in range(3):
            try:
                result = self._client.put_object(
                    Bucket=self._bucket,
                    Key=name,
                    Body=data,
                    IfNoneMatch="*",
                    ChecksumSHA256=checksum,
                )
            except Exception as exc:
                code = _error_code(exc)
                if code in {"ConditionalRequestConflict", "409"} and attempt < 2:
                    continue
                if code not in {"PreconditionFailed", "412"}:
                    raise
                # One GET binds the comparison and the winning revision atomically.
                revision, existing = self._read(name, None)
                if existing != data:
                    raise ValueError(f"Immutable object conflict for {key}") from exc
                return revision
            return _version(result.get("VersionId"))

    def _read(self, name: str, revision: str | None) -> tuple[str, bytes]:
        params = {} if revision is None else {"VersionId": _version(revision)}
        result = self._client.get_object(Bucket=self._bucket, Key=name, **params)
        with closing(result["Body"]) as body:
            actual = _version(result.get("VersionId"))
            if revision is not None and actual != revision:
                raise ValueError("Unexpected S3 object version")
            data = body.read()
            if result.get("ContentLength", len(data)) != len(data):
                raise ValueError("Incomplete S3 object")
            return actual, data

    def get(self, key: str, revision: str | None = None) -> bytes:
        return self._read(self._key(key), revision)[1]

    def reference(self, key: str) -> ObjectRef:
        """Pin independently published metadata, such as a late finding."""
        head = self._client.head_object(
            Bucket=self._bucket, Key=self._key(key), ChecksumMode="ENABLED"
        )
        return ObjectRef(
            revision=_version(head.get("VersionId")),
            sha256=b64decode(head["ChecksumSHA256"], validate=True).hex(),
            size_bytes=head["ContentLength"],
        )

    def keys(self, prefix: str) -> Iterator[str]:
        if not relative(prefix, prefix=True):
            raise ValueError("Expected a relative artifact prefix")
        scope = self._root + prefix
        params = {"Bucket": self._bucket, "Prefix": scope}
        seen = set()
        while True:
            page = self._client.list_objects_v2(**params)
            if page.get("Name", self._bucket) != self._bucket or page.get("Prefix", scope) != scope:
                raise ValueError("Unexpected S3 listing scope")
            for entry in page.get("Contents", ()):
                name = entry["Key"]
                key = name.removeprefix(self._root)
                if name.startswith(scope) and relative(key):
                    yield key
            if not page["IsTruncated"]:
                return
            token = page.get("NextContinuationToken")
            if not token or token in seen:
                raise ValueError("Invalid S3 pagination token")
            params["ContinuationToken"] = token
            seen.add(token)

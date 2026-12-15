"""A small versioned S3 service. All failures happen in-process."""

from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from threading import Lock


class ServiceError(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.response = {
            "ResponseMetadata": {"HTTPStatusCode": status},
            "Error": {"Code": code, "Message": "synthetic failure"},
        }


def checksum(data):
    return b64encode(sha256(data).digest()).decode()


class VersionedClient:
    """Use opaque, non-ETag version IDs, short pages and real streaming bodies."""

    def __init__(self):
        self.versions = {}
        self.calls = []
        self.streams = []
        self._lock = Lock()

    def seed(self, bucket, key, data):
        versions = self.versions.setdefault((bucket, key), {})
        version = f"version+{len(versions) + 1}/="
        versions[version] = data
        return version

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch, ChecksumSHA256):
        assert IfNoneMatch == "*" and checksum(Body) == ChecksumSHA256
        with self._lock:
            self.calls.append(("put", Bucket, Key, None))
            if (Bucket, Key) in self.versions:
                raise ServiceError(412, "PreconditionFailed")
            version = self.seed(Bucket, Key, Body)
        return {"VersionId": version, "ETag": '"opaque"', "ChecksumSHA256": ChecksumSHA256}

    def _object(self, bucket, key, version):
        versions = self.versions.get((bucket, key))
        if not versions:
            raise ServiceError(404, "NoSuchKey")
        if version is None:
            version = next(reversed(versions))
        if version not in versions:
            raise ServiceError(404, "NoSuchVersion")
        data = versions[version]
        return {
            "VersionId": version,
            "ContentLength": len(data),
            "ETag": '"opaque"',
            "ChecksumSHA256": checksum(data),
        }, data

    def head_object(self, *, Bucket, Key, ChecksumMode):
        assert ChecksumMode == "ENABLED"
        self.calls.append(("head", Bucket, Key, None))
        return self._object(Bucket, Key, None)[0]

    def get_object(self, *, Bucket, Key, VersionId=None):
        self.calls.append(("get", Bucket, Key, VersionId))
        metadata, data = self._object(Bucket, Key, VersionId)
        body = BytesIO(data)
        self.streams.append(body)
        return {**metadata, "Body": body}

    def list_objects_v2(self, *, Bucket, Prefix, ContinuationToken=None):
        self.calls.append(("list", Bucket, Prefix, ContinuationToken))
        keys = sorted(k for b, k in self.versions if b == Bucket and k.startswith(Prefix))
        start = int(ContinuationToken.removeprefix("next:")) if ContinuationToken else 0
        page = keys[start : start + 2]
        more = start + len(page) < len(keys)
        response = {"Name": Bucket, "Prefix": Prefix, "IsTruncated": more}
        if page:
            response["Contents"] = [{"Key": key} for key in page]
        if more:
            response["NextContinuationToken"] = f"next:{start + len(page)}"
        return response

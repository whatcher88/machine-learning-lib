"""Protocol-level regression tests with no installed SDK or account."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest
from fake_s3 import ServiceError

from machine_learning_lib.backends.cloud.s3 import S3ArtifactStore

BUCKET = "example-ml"
ROOT = "tenant/runs/"


def test_immutable_replay_and_pinned_reads(objects, client):
    version = objects.put("a", b"original")
    assert objects.put("a", b"original") == version
    with pytest.raises(ValueError, match="conflict"):
        objects.put("a", b"other")
    assert len(client.versions[BUCKET, ROOT + "a"]) == 1
    client.seed(BUCKET, ROOT + "a", b"new head")
    assert objects.get("a") == b"new head"
    assert objects.get("a", version) == b"original"
    with pytest.raises(ServiceError, match="NoSuchVersion"):
        objects.get("a", "missing")
    with pytest.raises(ServiceError, match="NoSuchKey"):
        objects.get("missing")


def test_competing_writers_converge_only_on_the_winning_bytes(objects, client):
    def write(data):
        try:
            return objects.put("object", data)
        except ValueError as exc:
            assert "conflict" in str(exc)
            return None

    values = [b"A", b"B"] * 8
    with ThreadPoolExecutor(4) as pool:
        revisions = list(pool.map(write, values))
    ((winner, body),) = client.versions[BUCKET, ROOT + "object"].items()
    assert revisions == [winner if value == body else None for value in values]


@pytest.mark.parametrize("competing", [None, b"same", b"changed"])
def test_conditional_conflict_retries_only_with_precondition(
    objects, client, monkeypatch, competing
):
    create = client.put_object
    attempts = []

    def race(**kwargs):
        attempts.append(kwargs["IfNoneMatch"])
        if len(attempts) == 1:
            if competing:
                client.seed(BUCKET, ROOT + "key", competing)
            raise ServiceError(409, "ConditionalRequestConflict")
        return create(**kwargs)

    monkeypatch.setattr(client, "put_object", race)
    if competing == b"changed":
        with pytest.raises(ValueError, match="conflict"):
            objects.put("key", b"same")
    else:
        assert objects.put("key", b"same") == next(iter(client.versions[BUCKET, ROOT + "key"]))
    assert attempts == ["*", "*"]


@pytest.mark.parametrize(
    "status,code",
    [
        (403, "AccessDenied"),
        (409, "OperationAborted"),
        (503, "SlowDown"),
        (409, "ConditionalRequestConflict"),
    ],
)
def test_service_errors_are_bounded_and_never_assumed_to_be_replays(
    objects, client, monkeypatch, status, code
):
    attempts = []

    def fail(**kwargs):
        attempts.append(kwargs)
        assert len(attempts) < 5
        raise ServiceError(status, code)

    monkeypatch.setattr(client, "put_object", fail)
    with pytest.raises(ServiceError, match=code):
        objects.put("key", b"x")
    assert not client.calls
    assert len(attempts) == (3 if code == "ConditionalRequestConflict" else 1)


@pytest.mark.parametrize("version", [None, "", "null"])
def test_no_etag_or_null_version_fallback(objects, client, monkeypatch, version):
    response = {"ETag": '"unusable"'}
    if version is not None:
        response["VersionId"] = version
    monkeypatch.setattr(client, "put_object", lambda **_: response)
    with pytest.raises(ValueError, match="version"):
        objects.put("key", b"x")
    body = BytesIO(b"x")
    monkeypatch.setattr(client, "get_object", lambda **_: {**response, "Body": body})
    with pytest.raises(ValueError, match="version"):
        objects.get("key")
    assert body.closed


@pytest.mark.parametrize("fault", ["version", "short", "interrupted"])
def test_failed_streams_are_closed(objects, client, monkeypatch, fault):
    class Body(BytesIO):
        def read(self):
            if fault == "interrupted":
                raise OSError("interrupted")
            return super().read()

    body = Body(b"x")
    response = {"Body": body, "VersionId": "v1", "ContentLength": 2 if fault == "short" else 1}
    monkeypatch.setattr(client, "get_object", lambda **_: response)
    with pytest.raises((ValueError, OSError)):
        objects.get("key", "v2" if fault == "version" else "v1")
    assert body.closed


@pytest.mark.parametrize(
    "uri",
    [
        "https://bucket/prefix",
        "s3:///missing",
        "s3://name@bucket/prefix",
        "s3://bucket:123",
        "s3://bucket/p?x",
        "s3://bucket/p#part",
        "s3://bucket//",
        "s3://bucket/a//b",
        "s3://bucket/a/../b",
        "s3://bucket/./b",
        "s3://bucket/a\nb",
        "s3://bucket/a\\b",
    ],
)
def test_invalid_location_never_reaches_the_client(client, uri):
    with pytest.raises(ValueError):
        S3ArtifactStore(client, s3_prefix=uri)
    assert not client.calls


@pytest.mark.parametrize(
    "key",
    [
        "/root",
        "../parent",
        "a/./b",
        "a/../b",
        "a//b",
        "a\\b",
        "s3://foreign/key",
        "a\0b",
    ],
)
def test_nonrelative_keys_and_prefixes_fail_locally(objects, client, key):
    with pytest.raises(ValueError):
        objects.put(key, b"x")
    with pytest.raises(ValueError):
        objects.get(key)
    with pytest.raises(ValueError):
        list(objects.keys(key))
    assert not client.calls


@pytest.mark.parametrize(
    "uri,root",
    [
        ("s3://example-ml", ""),
        ("s3://example-ml/", ""),
        ("s3://example-ml/tenant/runs", ROOT),
        ("s3://example-ml/tenant/runs/", ROOT),
    ],
)
def test_bucket_and_prefix_boundaries_on_every_page(client, uri, root):
    store = S3ArtifactStore(client, s3_prefix=uri)
    keys = ["job/a b", "job/b+%2F", "job/c", "job/ñ", "job/Ω"]
    for key in keys:
        store.put(key, b"")
    client.seed("other-ml", root + "job/foreign", b"x")
    client.seed(BUCKET, root + "job-sibling/a", b"x")
    if root:
        client.seed(BUCKET, root.rstrip("/") + "-sibling/job/a", b"x")
    assert list(store.keys("job/")) == keys
    assert [c for c in client.calls if c[0] == "list"] == [
        ("list", BUCKET, root + "job/", token) for token in (None, "next:2", "next:4")
    ]
    assert list(store.keys("empty/")) == []
    assert list(store.keys("")) == sorted([*keys, "job-sibling/a"])


def test_listing_does_not_trust_unrelated_keys(objects, client, monkeypatch):
    page = {
        "Contents": [
            {"Key": k}
            for k in [
                ROOT + "a/one",
                "elsewhere/a/two",
                ROOT + "ab/three",
                ROOT + "a/../four",
                ROOT + "a/",
            ]
        ],
        "IsTruncated": False,
    }
    monkeypatch.setattr(client, "list_objects_v2", lambda **_: page)
    assert list(objects.keys("a/")) == ["a/one"]


@pytest.mark.parametrize("token", [None, "repeated"])
def test_incomplete_listing_fails_instead_of_losing_runs_or_looping(
    objects, client, monkeypatch, token
):
    calls = []

    def broken(**kwargs):
        calls.append(kwargs)
        assert len(calls) <= 2
        return {"IsTruncated": True, "NextContinuationToken": token}

    monkeypatch.setattr(client, "list_objects_v2", broken)
    with pytest.raises(ValueError, match="pagination"):
        list(objects.keys("a/"))

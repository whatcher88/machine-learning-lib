"""Late, independently versioned reviews travel through the existing sync API."""

import json

import pytest

import machine_learning_lib as ml
from machine_learning_lib.backends.cloud.outputs import CloudSource, publish_outputs
from machine_learning_lib.backends.cloud.s3 import S3Source

RUN = "train-1"


@pytest.fixture
def source(staged, objects):
    inputs, worker = staged
    publish_outputs(objects, inputs, worker)
    return S3Source(objects, project_name="example")


def test_late_findings_refresh_metadata_only_and_recompute_evidence(
    source, example_project, client
):
    (first,) = ml.sync(project=example_project, source=source, run_id=RUN)
    assert first["status"] == "imported"
    report = {
        "finding_id": "agent/review-1",
        "author": "reviewer",
        "evidence": {"metric": "test/units_mae", "candidate": 999},
    }
    ref = source.publish_finding(RUN, report)
    assert source.publish_finding(RUN, dict(reversed(report.items()))) == ref
    with pytest.raises(ValueError, match="conflict"):
        source.publish_finding(RUN, {**report, "author": "different"})
    assert CloudSource(source.store, project_name="example").findings(RUN) == [
        {**report, "run_id": RUN}
    ]
    client.calls.clear()
    for _ in range(2):
        (row,) = ml.sync(project=example_project, source=source, run_id=RUN)
        assert row["status"] == "refreshed"
        assert row["sync"]["manifest_sha256"] == first["sync"]["manifest_sha256"]
    (review,) = ml.findings(RUN, project=example_project)
    assert review["evidence"]["candidate"] == 0.75
    assert all(
        op != "put" and (op == "list" or key.endswith("/manifest.json") or "/findings/" in key)
        for op, _, key, _ in client.calls
    )
    assert [
        version for op, _, key, version in client.calls if op == "get" and "/findings/" in key
    ] == [ref.revision] * 2


def test_corrections_are_imported_after_their_parents_even_on_fresh_sync(source, example_project):
    for finding_id, previous in [
        ("one", None),
        ("two", "one"),
        ("three", "two"),
        ("four", "three"),
    ]:
        source.publish_finding(
            RUN, {"finding_id": finding_id, "author": "a", "supersedes": previous}
        )
    assert [f["finding_id"] for f in source.findings(RUN)] == ["one", "two", "three", "four"]
    (row,) = ml.sync(project=example_project, source=source, run_id=RUN)
    assert row["status"] == "imported"
    reviews = ml.findings(RUN, project=example_project)
    assert [r["finding_id"] for r in reviews if not r["superseded"]] == ["four"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"finding_id": ""},
        {"author": ""},
        {"run_id": "other"},
        {"supersedes": "unknown"},
        {"supersedes": "review"},
    ],
)
def test_reject_invalid_reports_before_create(source, client, invalid):
    client.calls.clear()
    with pytest.raises(ValueError):
        source.publish_finding(RUN, {"finding_id": "review", "author": "me", **invalid})
    assert not any(call[0] == "put" for call in client.calls)


def test_finding_is_pinned_between_head_and_get(source, client, monkeypatch):
    report = {"finding_id": "review", "author": "me", "run_id": RUN}
    ref = source.publish_finding(RUN, report)
    head = client.head_object

    def replaced(**kwargs):
        metadata = head(**kwargs)
        client.seed(kwargs["Bucket"], kwargs["Key"], b"{}")
        return metadata

    monkeypatch.setattr(client, "head_object", replaced)
    assert source.findings(RUN) == [report]
    assert client.calls[-1][-1] == ref.revision
    assert source.read_finding(RUN, "review", ref) == report


@pytest.mark.parametrize("fault", ["checksum", "ownership", "unavailable"])
def test_damaged_late_finding_preserves_verified_receipt(
    source, client, example_project, monkeypatch, fault
):
    (first,) = ml.sync(project=example_project, source=source, run_id=RUN)
    source.publish_finding(RUN, {"finding_id": "new", "author": "me"})
    (location,) = [k for k in client.versions if "/findings/" in k[1]]
    if fault == "ownership":
        other = {"run_id": "wrong", "finding_id": "new", "author": "me"}
        client.seed(*location, json.dumps(other).encode())
    else:
        head = client.head_object

        def broken(**kwargs):
            metadata = head(**kwargs)
            if fault == "checksum":
                metadata["ChecksumSHA256"] = "A" * 43 + "="
            else:
                metadata["VersionId"] = "not-found"
            return metadata

        monkeypatch.setattr(client, "head_object", broken)
    (row,) = ml.sync(project=example_project, source=source, run_id=RUN)
    assert row["status"] == "pending"
    assert row["sync"]["last_success"] == first["sync"]["last_success"]
    assert not ml.findings(RUN, project=example_project)

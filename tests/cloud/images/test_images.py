"""The Docker and ECR edges are local doubles, including mutable-tag races."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from machine_learning_lib.backends.cloud.build import (
    Docker,
    Evidence,
    build_image,
    publish_image,
)
from machine_learning_lib.backends.cloud.images import ImageReceipt

ID = "sha256:" + "4" * 64
ACCOUNT = "123456789012"
DEST = ACCOUNT + ".dkr.ecr.us-east-1.amazonaws.com/example-cpu"
MANIFEST = json.dumps({"schemaVersion": 2, "config": {"digest": ID}})
DIGEST = "sha256:" + sha256(MANIFEST.encode()).hexdigest()


class Engine:
    def __init__(self, target, wheel):
        self.evidence = Evidence(
            schema_version=1,
            target_digest=target.digest,
            base_digest=target.base_digest,
            platform=target.platform,
            python=target.python,
            device="cpu",
            package_versions={"machine-learning-lib": "0.1.0.dev0"},
            package_digest=wheel.sha256,
            runtime_digest="a" * 64,
            catalog=target.consumer.catalog,
        )
        self.pushed = []
        self.inspected = []

    def build(self, context, target):
        assert (context / "target.json").read_text() == target.model_dump_json()
        return ID

    def inspect(self, image_id):
        self.inspected.append(image_id)
        return self.evidence

    def push(self, image_id, destination):
        self.pushed.append((image_id, destination))
        return DIGEST


class Ecr:
    meta = SimpleNamespace(region_name="us-east-1")

    def __init__(self):
        self.image = {
            "registryId": ACCOUNT,
            "repositoryName": "example-cpu",
            "imageId": {"imageDigest": DIGEST},
            "imageManifest": MANIFEST,
        }

    def batch_get_image(self, **kwargs):
        assert kwargs == {
            "registryId": ACCOUNT,
            "repositoryName": "example-cpu",
            "imageIds": [{"imageDigest": DIGEST}],
        }
        return {"images": [self.image], "failures": []}


@pytest.fixture
def engine(target, wheel):
    return Engine(target, wheel)


def build(project, target, engine):
    return build_image(project, "remote", target=target, wheelhouse=project.root, docker=engine)


def publish(project, target, built, engine, ecr):
    return publish_image(
        project, "remote", built, target=target, registry_id=ACCOUNT, docker=engine, ecr=ecr
    )


def test_build_then_push_uses_registry_digest_and_reinspects(project, target, engine):
    from machine_learning_lib.backends.cloud.build import BuiltImage

    built = build(project, target, engine)
    assert not engine.pushed and engine.inspected == [ID]
    saved = BuiltImage.model_validate_json(built.model_dump_json())
    receipt = publish(project, target, saved, engine, Ecr())
    assert isinstance(receipt, ImageReceipt)
    assert receipt.image_uri == DEST + "@" + DIGEST
    assert receipt.package_digest == engine.evidence.package_digest
    assert receipt.catalog == target.consumer.catalog
    assert receipt.runtime_digest == engine.evidence.runtime_digest
    assert receipt.base_digest == target.base_digest
    assert engine.inspected == [ID, ID] and engine.pushed == [(ID, DEST)]
    assert not (project.root / "cpu.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        "path",
        "kind",
        "name",
        "missing",
        "device",
        "platform",
        "python",
        "target_digest",
        "package_digest",
        "base_digest",
        "package_versions",
    ],
)
def test_bad_inspection_blocks_build(project, target, engine, change):
    record = engine.evidence.model_dump()
    if change == "missing":
        record["catalog"] = record["catalog"][1:]
    elif change in {"path", "kind", "name"}:
        record["catalog"][0][change] = "old"
    else:
        record[change] = {
            "platform": "linux/arm64",
            "python": "3.12",
            "device": "cuda",
            "base_digest": ID,
            "package_versions": {},
        }.get(change, "0" * 64)
    engine.evidence = Evidence.model_validate(record)
    with pytest.raises(ValueError):
        build(project, target, engine)
    assert not engine.pushed


@pytest.mark.parametrize(
    "change", ["runtime", "region", "repository", "device", "base", "registry", "wheel"]
)
def test_changed_after_build_fails_before_push(project, target, engine, change):
    built = build(project, target, engine)
    ecr = Ecr()
    if change == "runtime":
        engine.evidence = engine.evidence.model_copy(update={"runtime_digest": "3" * 64})
    elif change == "region":
        project.marker.profiles["remote"].region = "us-west-1"
    elif change == "repository":
        project.marker.images["cpu"].repository = "other"
    elif change == "device":
        project.marker.profiles["remote"].device = "cuda"
    elif change == "base":
        project.marker.images["cpu"].base = "other@" + ID
    elif change == "registry":
        ecr.meta = SimpleNamespace(region_name="us-west-2")
    else:
        (project.root / "src/example_ml/evaluators/__init__.py").write_text("# removed export")
    with pytest.raises(ValueError):
        publish(project, target, built, engine, ecr)
    assert not engine.pushed


@pytest.mark.parametrize(
    "bad",
    [
        {"imageId": {"imageDigest": ID}},
        {"registryId": "000000000000"},
        {"repositoryName": "other"},
        {"imageManifest": "{}"},
    ],
)
def test_no_receipt_for_wrong_registry_result(project, target, engine, bad):
    built = build(project, target, engine)
    ecr = Ecr()
    ecr.image.update(bad)
    with pytest.raises(ValueError):
        publish(project, target, built, engine, ecr)


def test_manifest_must_identify_the_inspected_image(project, target, engine):
    wrong = "sha256:" + "7" * 64
    engine.build = lambda *args: wrong
    built = build(project, target, engine)
    with pytest.raises(ValueError, match="config"):
        publish(project, target, built, engine, Ecr())


def test_docker_invocation_is_offline_and_uses_a_fresh_process(
    monkeypatch, engine, target, tmp_path
):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assert args[0] == "docker" and kwargs["check"]
        if args[1:3] == ["image", "inspect"]:
            return SimpleNamespace(stdout="linux/amd64\n")
        if "build" in args:
            Path(args[args.index("--iidfile") + 1]).write_text(ID)
            assert "--pull=false" in args and "--network=none" in args
            assert "BASE_IMAGE=" + target.base_image in args
            assert args[-1] == str(tmp_path)
        if args[1] == "run":
            assert "--pull=never" in args and "--network=none" in args
            assert args[-5:] == [
                ID,
                "-I",
                "-B",
                "-m",
                "machine_learning_lib.backends.cloud.build.probe",
            ]
            return SimpleNamespace(stdout=engine.evidence.model_dump_json())
        if "push" in args:
            return SimpleNamespace(stdout=f"tag: digest: {DIGEST} size: 1234\n")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr("subprocess.run", run)
    docker = Docker()
    assert docker.build(tmp_path, target) == ID
    assert docker.inspect(ID) == engine.evidence
    assert docker.push(ID, DEST) == DIGEST
    assert calls[0][1:3] == ["image", "inspect"]

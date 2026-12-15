"""The build receives a new directory with only the authorized payload."""

from dataclasses import replace
from hashlib import sha256
from zipfile import ZipFile

import pytest

from machine_learning_lib.backends.cloud.build import TargetLock
from machine_learning_lib.backends.cloud.build.context import prepare_context


def update(target, **fields):
    return TargetLock.model_validate({**target.model_dump(), **fields})


def test_no_checkout_or_directory_copy(project, wheel, target):
    for name in (".env", ".git/config", ".aws/credentials", "other-1-py3-none-any.whl"):
        path = project.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"not for the daemon")
    with prepare_context(target, project.root, wheel=wheel) as context:
        assert not context.is_relative_to(project.root)
        files = {p.relative_to(context).as_posix() for p in context.rglob("*") if p.is_file()}
        assert files == {
            "Dockerfile",
            "requirements.lock",
            "target.json",
            "wheelhouse/" + wheel.filename,
        }
        assert (context / "wheelhouse" / wheel.filename).read_bytes() == wheel.data
        assert TargetLock.model_validate_json((context / "target.json").read_bytes()) == target
        assert (context / "requirements.lock").read_text().strip() == (
            f"/opt/wheelhouse/{wheel.filename} --hash=sha256:{wheel.sha256}"
        )
        recipe = (context / "Dockerfile").read_text()
        assert "--require-hashes" in recipe and "--no-index" in recipe
        assert "COPY ." not in recipe
    assert not context.exists()


def test_changed_wheel_or_wrong_package(project, target, wheel):
    for bad in (replace(wheel, data=wheel.data + b"x"), replace(wheel, package="other")):
        with (
            pytest.raises(ValueError, match="wheel|package|contain"),
            prepare_context(target, project.root, wheel=bad),
        ):
            pytest.fail("accepted changed wheel")
    with (
        pytest.raises(ValueError, match="wheel|hash"),
        prepare_context(
            update(target, wheels={wheel.filename: "1" * 64}), project.root, wheel=wheel
        ),
    ):
        pytest.fail("accepted changed wheel lock")


@pytest.mark.parametrize(
    "name",
    [
        "../a-1-py3-none-any.whl",
        "data.csv",
        "foo-1-cp310-cp310-manylinux2014_x86_64.whl",
        "bar-1-cp311-cp311-macosx_12_0_arm64.whl",
        "a-1-py3-none-any.whl\n--index-url x",
    ],
)
def test_unsafe_or_other_platform_wheels(target, name):
    with pytest.raises(ValueError):
        update(target, wheels={**target.wheels, name: "a" * 64})


def test_dependency_symlinks_and_mismatched_bytes(tmp_path, target, wheel):
    name = "dep-1-py3-none-any.whl"
    path = tmp_path / name
    target = update(target, wheels={**target.wheels, name: wheel.sha256})
    (tmp_path / "outside").write_bytes(wheel.data)
    path.symlink_to(tmp_path / "outside")
    with (
        pytest.raises(ValueError, match="regular"),
        prepare_context(target, tmp_path, wheel=wheel),
    ):
        pytest.fail("copied symbolic link")
    path.unlink()
    path.write_bytes(b"wrong")
    with (
        pytest.raises(ValueError, match="hash"),
        prepare_context(target, tmp_path, wheel=wheel),
    ):
        pytest.fail("copied corrupt dependency")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_base_recipe(device, tmp_path):
    name = "machine_learning_lib-1.0-py3-none-any.whl"
    with ZipFile(tmp_path / name, "w") as archive:
        for part in ("WHEEL", "METADATA", "RECORD"):
            archive.writestr("machine_learning_lib-1.0.dist-info/" + part, "")
    target = TargetLock(
        schema_version=1,
        base_image="python@sha256:" + "a" * 64,
        device=device,
        wheels={name: sha256((tmp_path / name).read_bytes()).hexdigest()},
    )
    with prepare_context(target, tmp_path, base=True) as root:
        recipe = (root / "Dockerfile").read_text()
        assert (
            'ENTRYPOINT ["python", "-I", "-B", "-m", "machine_learning_lib.backends.cloud.container"]'
            in recipe
        )
        assert f"--base {device}" in recipe
        assert "--no-index" in recipe and "--require-hashes" in recipe
        assert "COPY ." not in recipe


def test_consumer_with_packaged_secrets_is_rejected(project, target):
    from machine_learning_lib.artifacts import build_wheel

    (project.root / "src/example_ml/.env").write_text("synthetic")
    wheel = build_wheel(project.root, "example_ml", cache_dir=project.root / ".ml")
    target = update(target, wheels={wheel.filename: wheel.sha256})
    with (
        pytest.raises(ValueError, match="credential"),
        prepare_context(target, project.root, wheel=wheel),
    ):
        pytest.fail("included private file")


@pytest.mark.parametrize(
    "base",
    ["ml-cpu:latest", "ml-cpu@sha256:deadbeef", "https://user@host/private@sha256:" + "a" * 64],
)
def test_base_requires_a_trusted_digest(target, base):
    with pytest.raises(ValueError, match="base_image"):
        update(target, base_image=base)


def test_dependency_wheel_is_mounted_only_for_install(tmp_path, target, wheel):
    name = "dep-1-py3-none-any.whl"
    with ZipFile(tmp_path / name, "w") as archive:
        for part in ("WHEEL", "METADATA", "RECORD"):
            archive.writestr("dep-1.dist-info/" + part, "")
    digest = sha256((tmp_path / name).read_bytes()).hexdigest()
    target = update(target, wheels={**target.wheels, name: digest})
    with prepare_context(target, tmp_path, wheel=wheel) as context:
        assert list((context / "wheelhouse").iterdir()) == [
            context / "wheelhouse" / wheel.filename
        ]
        assert (context / "dependencies" / name).read_bytes() == (tmp_path / name).read_bytes()
        assert (
            f"/mnt/context/dependencies/{name} --hash=sha256:{digest}"
            in (context / "requirements.lock").read_text()
        )
        assert "--mount=type=bind,target=/mnt/context" in (context / "Dockerfile").read_text()

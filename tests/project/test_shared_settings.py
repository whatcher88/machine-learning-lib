"""One mlproject.yaml can hold the settings of several model folders."""

import json
import os
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.api import images
from machine_learning_lib.api.locations import model_location
from machine_learning_lib.backends import local
from machine_learning_lib.backends.cloud.images import image_receipt
from machine_learning_lib.config import ConfigError, discover_project, open_project
from machine_learning_lib.config._schema import DatasetConfig

SETTINGS = """
templates: configs
images:
  cpu: {base: ml-cpu, repository: example-cpu, receipt: infrastructure/image.json}
profiles:
  local: {backend: local}
  cloud:
    backend: sagemaker
    region: us-east-1
    role_arn: arn:aws:iam::123456789012:role/Training
    s3_prefix: s3://example-ml/
    image: cpu
    instance_type: ml.m5.large
    instance_count: 1
    timeout_seconds: 300
    max_concurrent_jobs: 1
models:
  first: {project_name: shop-first, s3_folder: one}
  second: {project_name: shop-second}
"""
RECEIPT = {
    "schema_version": 1,
    "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/example-cpu@sha256:" + "1" * 64,
    "base_digest": "sha256:" + "2" * 64,
    "runtime_digest": "3" * 64,
    "package_digest": None,
    "package_versions": {},
    "catalog": [],
    "device": "cpu",
}
CONFIG = {
    "model_name": "mae",
    "profile": "local",
    "problem": "regression",
    "dataset": {
        "source": {"uri": "rows.parquet", "train": "part == 'train'", "test": "part == 'test'"},
        "key": ["row_id"],
        "features": ["price"],
        "label": {"definition": "units", "dtype": "int"},
    },
    "pipeline": {"estimator": {"name": "linear_regression"}},
    "trainer": {"seed": 1, "strategy": {"optimize": "mae"}},
    "evaluation": {"metrics": [{"name": "mae"}]},
    "leaderboard": {"name": "units"},
    "tasks": {"train": {"outputs": {"predictions": True}}},
}
BOARD = {"name": "units", "version": 1, "reference": "mae", "vary": ["trainer.seed"]}


@pytest.fixture
def shop(tmp_path, monkeypatch):
    monkeypatch.delenv("ML_PROJECT", raising=False)
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    root = tmp_path / "shop"
    for folder in ("first/configs", "second/configs", "leaderboards", "infrastructure"):
        (root / folder).mkdir(parents=True)
    (root / "mlproject.yaml").write_text(SETTINGS)
    (root / "infrastructure/image.json").write_text(json.dumps(RECEIPT))
    (root / "leaderboards/units.yaml").write_text(yaml.safe_dump(BOARD))
    (root / "first/configs/mae.yaml").write_text(yaml.safe_dump(CONFIG))
    pd.DataFrame(
        {
            "row_id": [f"r{i:02}" for i in range(40)],
            "price": [float(i % 7) for i in range(40)],
            "units": [i % 7 * 2 for i in range(40)],
            "part": ["train"] * 30 + ["test"] * 10,
        }
    ).to_parquet(root / "first/rows.parquet", index=False)
    return root


def change(shop, **settings):
    path = shop / "mlproject.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **settings}))


def test_each_model_keeps_its_name_results_and_s3_folder(shop):
    first, second = open_project(shop / "first"), open_project(shop / "second")
    assert first.marker.project_name == "shop-first"
    assert second.marker.project_name == "shop-second"
    assert first.marker.profiles["cloud"].s3_prefix == "s3://example-ml/one"
    assert second.marker.profiles["cloud"].s3_prefix == "s3://example-ml/"
    assert first.root == shop / "first"
    assert first.templates == shop / "first/configs"
    assert first.results_path == shop / "first/.ml/results.duckdb"
    assert first.leaderboards == second.leaderboards == shop / "leaderboards"


def test_finds_the_model_from_its_own_folders(shop, monkeypatch):
    monkeypatch.chdir(shop / "first/configs")
    assert discover_project() == shop / "first"
    assert open_project().marker.project_name == "shop-first"
    config = DatasetConfig.from_yaml(shop / "first/configs/mae.yaml")
    assert config.source.uri == str(shop / "first/rows.parquet")
    uri, project = model_location("../first/train-1", open_project(shop / "second"))
    assert (uri, project.root) == ("duckdb://results/train-1/model", shop / "first")


def test_a_folder_can_still_have_its_own_settings(shop):
    (shop / "first/mlproject.yaml").write_text(
        "project_name: alone\nprofiles: {local: {backend: local}}\n"
    )
    project = open_project(shop / "first")
    assert project.marker.project_name == "alone"
    assert project.leaderboards == shop / "first/leaderboards"


def test_asks_for_a_listed_model(shop, monkeypatch):
    (shop / "third").mkdir()
    for selected in (shop, shop / "mlproject.yaml", shop / "third", shop / "missing"):
        with pytest.raises(ConfigError, match="first.*second"):
            open_project(selected)
    monkeypatch.chdir(shop)
    with pytest.raises(ConfigError, match="first.*second"):
        open_project()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"project_name": "shop"}, "project_name"),
        ({"components": {"package": "shop_ml"}}, "components"),
        ({"models": {"first": {"project_name": "a"}, "second": {"project_name": "a"}}}, "distinct"),
        ({"models": {"first": {"project_name": "a", "timeout_seconds": 9}}}, "timeout_seconds"),
        ({"models": {"first": {}}}, "models.first.project_name"),
        ({"template": "configs"}, "template"),
    ],
)
def test_refuses_unclear_settings(shop, settings, message):
    change(shop, **settings)
    with pytest.raises(ConfigError, match=message):
        open_project(shop / "first")


def test_models_share_one_image_file(shop):
    for name in ("first", "second"):
        project = open_project(shop / name)
        profile = project.marker.profiles["cloud"]
        assert image_receipt(project, profile).image_uri == RECEIPT["image_uri"]
    (shop / "infrastructure/image.json").rename(shop.parent / "image.json")
    change(shop, images={"cpu": {"base": "b", "repository": "r", "receipt": "../image.json"}})
    project = open_project(shop / "first")
    with pytest.raises(ValueError, match="image receipt"):
        image_receipt(project, project.marker.profiles["cloud"])


def test_image_commands_use_the_shared_folder(shop, monkeypatch):
    lock = shop / "infrastructure/image.lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(
        images.build, "TargetLock", SimpleNamespace(model_validate_json=lambda data: data)
    )
    for name in ("first", "second"):
        _, data, built, receipt = images._paths(open_project(shop / name), "cloud", None)
        assert data == b"{}"
        assert receipt == shop / "infrastructure/image.json"
        assert built.is_relative_to(shop / ".ml/images")


def test_trains_ranks_and_scores_again(shop, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    change(shop, tracking={"provider": "wandb", "project": "shop"})
    trained = ml.run("mae", project=shop / "first")
    assert trained.status == "completed"
    board = ml.project(shop / "first")
    assert [r["run_id"] for r in ml.leaderboard("units", project=board)["entries"]] == [
        trained.run_id
    ]

    # Scoring an older run starts the library build that trained it. That build may not
    # know shared or W&B settings, so it must get a file in the original format.
    seen = []
    worker = local._worker

    def record(python, work):
        folder = Path(json.loads((work / "input.json").read_text())["project"])
        seen.append(yaml.safe_load((folder / "mlproject.yaml").read_text()))
        return worker(python, work)

    monkeypatch.setattr(local, "_worker", record)
    report = ml.run("mae", project=shop / "first", task="evaluate", source_run_id=trained.run_id)
    assert report.metrics == trained.metrics
    assert not seen[0].keys() & {"models", "tracking"}
    assert seen[0]["project_name"] == "shop-first"


def test_existing_results_open_after_moving_the_settings(shop, tmp_path):
    """Moving the settings of a model to the shared file keeps its runs."""
    alone = copytree(shop / "first", tmp_path / "alone/first")
    (alone / "mlproject.yaml").write_text(
        "project_name: shop-first\ntemplates: configs\nprofiles: {local: {backend: local}}\n"
    )
    copytree(shop / "leaderboards", alone / "leaderboards")
    run = ml.run("mae", project=alone)
    copytree(alone / ".ml", shop / "first/.ml")
    assert ml.project(shop / "first").get_run(run.run_id).metrics == run.metrics

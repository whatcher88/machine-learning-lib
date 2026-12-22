"""Prepare once, train several configs and chain models across project folders."""

import json
import os
import sys
from contextlib import redirect_stdout
from hashlib import md5
from io import BytesIO, StringIO
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace
from uuid import uuid4

import duckdb
import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.backends.cloud import aws
from machine_learning_lib.backends.cloud.s3 import S3ArtifactStore
from machine_learning_lib.cli import main

UPSTREAM = '''
import machine_learning_lib as ml

def prepare(uri: str):
    rows = ml.read_parquet(uri)
    return rows.assign(label=rows["units"] > 2)
'''

DOWNSTREAM = '''
import machine_learning_lib as ml

def prepare(uri: str, first_model: str, chance_min: float = 0.5):
    rows = ml.read_parquet(uri).set_index("row_id", drop=False)
    chance = ml.load(first_model).predict(rows).probability
    return rows[chance >= chance_min].assign(label=rows["units"])
'''

BOARD = {
    "name": "units",
    "version": 1,
    "reference": "reference",
    "vary": ["model_name", "trainer.seed"],
}


def config(name, problem, estimator, metric, source=None, **dataset):
    if source is not None:
        dataset["source"] = source
    return {
        "model_name": name,
        "profile": "local",
        "problem": problem,
        "dataset": {"features": ["price", "stock"], **dataset},
        "pipeline": {"estimator": estimator},
        "trainer": {"seed": 1, "strategy": {"optimize": metric}},
        "evaluation": {"metrics": [{"name": metric}]},
        "tasks": {"train": {"outputs": {"predictions": True}}},
    }


def use(root, source, *names):
    """Point configs at a dataset, as a person does after preparing it."""
    for name in names:
        path = root / f"templates/{name}.yaml"
        body = yaml.safe_load(path.read_text())
        body["dataset"]["source"] = source
        path.write_text(yaml.safe_dump(body))


def table(source):
    return source["parameters"]["relation"]


def write_project(root, script, *configs):
    (root / "templates").mkdir(parents=True)
    # Two folders can share a project name.
    (root / "mlproject.yaml").write_text("project_name: demo\nprofiles: {local: {backend: local}}\n")
    (root / "dataset.py").write_text(script)
    for body in configs:
        (root / f"templates/{body['model_name']}.yaml").write_text(yaml.safe_dump(body))
    return root


def prepare(root, *options):
    """Return the source that the terminal command prints for the config."""
    with redirect_stdout(StringIO()) as output:
        assert main(["task", "prepare", "--project", str(root), *options]) == 0
    return json.loads(output.getvalue())["source"]


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Train a classifier, then use it from another folder to choose regression rows."""
    root = tmp_path_factory.mktemp("chain")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(root / "cache")))
        days = 60
        pd.DataFrame(
            {
                "row_id": [f"r{i:02}" for i in range(days)],
                "price": [float(i % 7) for i in range(days)],
                "stock": [i % 5 for i in range(days)],
                "units": [(i * 3) % 7 for i in range(days)],
                "partition": ["train"] * 36 + ["validation"] * 12 + ["test"] * 12,
            }
        ).to_parquet(root / "rows.parquet", index=False)
        binary = config("sells", "binary", {"name": "logistic_regression"}, "roc_auc")
        first = write_project(root / "first", UPSTREAM, binary)
        source = {"parameters": {"database": "dataset.duckdb", "relation": "own_rows"}}
        period = {"train": "partition == 'train'", "test": "partition == 'test'"}
        own = config(
            "own",
            "regression",
            {"name": "linear_regression"},
            "mae",
            source={**source, **period},
            key=["row_id"],
            label={"definition": "units", "dtype": "int"},
        )
        second = write_project(
            root / "second",
            DOWNSTREAM,
            config("mae", "regression", {"name": "linear_regression"}, "mae"),
            config("rmse", "regression", {"name": "linear_regression"}, "rmse"),
            own,
        )
        uri = str(root / "rows.parquet")
        use(first, prepare(first, "--uri", uri), "sells")
        upstream = ml.run("sells", project=first)
        model = f"../first/{upstream.run_id}"
        sources = [
            prepare(second, "--uri", uri, "--first-model", model, "--chance-min", cutoff)
            for cutoff in ("0.3", "0.6")
        ]
        yield {
            "root": root,
            "first": first,
            "second": second,
            "upstream": upstream,
            "model": model,
            "uri": uri,
            "sources": sources,
        }


def test_model_from_another_folder_chooses_the_rows(chain):
    rows = pd.read_parquet(chain["uri"]).set_index("row_id", drop=False)
    with ml.load(chain["upstream"].model_uri, project=chain["first"]) as own:
        chance = own.predict(rows).probability
    with ml.load(chain["model"], project=chain["second"]) as other:
        pd.testing.assert_series_equal(other.predict(rows).probability, chance)
    with duckdb.connect(str(chain["second"] / "dataset.duckdb"), read_only=True) as db:
        for source, cutoff in zip(chain["sources"], (0.3, 0.6), strict=True):
            saved = db.execute(f"SELECT row_id FROM {table(source)}").fetchall()
            assert [row_id for (row_id,) in saved] == list(rows.index[chance >= cutoff])
    assert chain["sources"][0] != chain["sources"][1]


def test_model_from_another_folder_keeps_the_digest_check(chain, tmp_path):
    root = copytree(chain["root"], tmp_path / "copy", ignore=lambda *_: ["cache"])
    second, run_id = root / "second", chain["upstream"].run_id
    store = root / "first/.ml/results.duckdb"
    before = store.read_bytes()
    ml.load(chain["model"], project=second).close()
    assert store.read_bytes() == before
    with pytest.raises(KeyError, match="Unknown run 'train-missing'"):
        ml.load("../first/train-missing", project=second)
    # The current project still refuses a file that it does not trust.
    exported = ml.export(run_id, project=root / "first", path="model.tar.gz")
    with pytest.raises(ValueError, match="trusted"):
        ml.load(str(exported), project=second)
    with duckdb.connect(str(store)) as db:
        db.execute("UPDATE artifacts SET sha256 = repeat('0', 64) WHERE output_key = 'model'")
        db.execute("UPDATE artifact_chunks SET sha256 = repeat('0', 64)")
    with pytest.raises(ValueError, match="(?i)digest|checksum|sha256"):
        ml.load(chain["model"], project=second)


def test_two_configs_train_from_one_dataset(chain, capsys):
    second, prepared = chain["second"], chain["sources"][0]
    use(second, prepared, "mae", "rmse")
    # Training needs neither the source files nor the earlier model.
    hidden = chain["first"].rename(chain["root"] / "hidden")
    source = chain["root"] / "rows.parquet"
    source.rename(chain["root"] / "hidden.parquet")
    try:
        runs = {}
        for model in ("mae", "rmse"):
            args = [model, "--project", str(second), "--json"]
            assert main(["validate", *args]) == 0
            capsys.readouterr()
            assert main(["run", *args]) == 0
            runs[model] = json.loads(capsys.readouterr().out)["run_id"]
    finally:
        hidden.rename(chain["first"])
        (chain["root"] / "hidden.parquet").rename(source)

    plans = [ml.inspect_run(run_id, project=second)["plan"] for run_id in runs.values()]
    assert plans[0]["partitions"] == plans[1]["partitions"]
    with duckdb.connect(str(second / "dataset.duckdb"), read_only=True) as db:
        saved = db.execute(f"SELECT partition, row_id FROM {table(prepared)}").fetchall()
    assert plans[0]["partitions"]["partitions"] == {
        name: [row_id for partition, row_id in saved if partition == name]
        for name in ("train", "validation", "test")
    }


def test_evaluate_never_scores_another_dataset(chain):
    second, (source, other) = chain["second"], chain["sources"]
    use(second, source, "mae")
    trained = ml.run("mae", project=second)
    exported = str(ml.export(trained.run_id, project=second))
    for model in (trained.run_id, exported):
        scored = ml.run("mae", project=second, task="evaluate", source=model)
        assert scored.metrics == trained.metrics
    # The config now names other rows. Only a replay still reads the original ones.
    use(second, other, "mae")
    # Several runs can save the same model file, so an exported file may name any of them.
    for model, run_id in ((trained.run_id, trained.run_id), (exported, "train-")):
        with pytest.raises(ValueError, match=f"--source-run-id {run_id}"):
            ml.run("mae", project=second, task="evaluate", source=model)
    replayed = ml.run("mae", project=second, task="evaluate", source_run_id=trained.run_id)
    assert replayed.metrics == trained.metrics


def test_config_with_its_own_source_is_unchanged(chain):
    second = chain["second"]
    with duckdb.connect(str(second / "dataset.duckdb")) as db:
        db.execute(
            "CREATE OR REPLACE TABLE own_rows AS SELECT * FROM read_parquet(?)", [chain["uri"]]
        )
    trained = ml.run("own", project=second)
    with duckdb.connect(str(second / "dataset.duckdb")) as db:
        db.execute("UPDATE own_rows SET units = units + 1 WHERE partition = 'test'")
    # These configs can still score a model on newer rows.
    scored = ml.run("own", project=second, task="evaluate", source=trained.run_id)
    assert scored.metrics != trained.metrics


def test_leaderboard_reads_each_config_source(chain):
    second, source = chain["second"], chain["sources"][0]
    (second / "leaderboards").mkdir()
    (second / "leaderboards/units.yaml").write_text(yaml.safe_dump(BOARD))
    for seed, name in enumerate(("reference", "challenger")):
        body = config(name, "regression", {"name": "linear_regression"}, "mae", source)
        body["trainer"]["seed"] = seed
        body["leaderboard"] = {"name": "units"}
        (second / f"templates/{name}.yaml").write_text(yaml.safe_dump(body))
    runs = [ml.run(name, project=second).run_id for name in ("reference", "challenger")]
    board = ml.leaderboard("units", project=second)
    assert {row["run_id"] for row in board["entries"] if row["rank"]} == set(runs)


class Bucket:
    """The S3 calls that saving and reading a dataset make."""

    def __init__(self):
        self.objects, self.downloads = {}, []

    def _etag(self, key):
        return f'"{md5(self.objects[key]).hexdigest()}"'

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch, ChecksumSHA256):
        assert Bucket == "models" and IfNoneMatch == "*" and Key not in self.objects
        self.objects[Key] = Body
        return {"VersionId": "1"}

    def list_objects_v2(self, *, Bucket, Prefix):
        assert Bucket == "models"
        keys = sorted(key for key in self.objects if key.startswith(Prefix))
        contents = [
            {"Key": key, "Size": len(self.objects[key]), "ETag": self._etag(key)} for key in keys
        ]
        return {"Contents": contents, "IsTruncated": False}

    def get_object(self, *, Bucket, Key, IfMatch):
        assert Bucket == "models" and IfMatch == self._etag(Key)
        self.downloads.append(Key)
        return {"Body": BytesIO(self.objects[Key])}


@pytest.fixture
def bucket(monkeypatch):
    """Only this process has the client, so the training worker cannot call S3."""
    client = Bucket()
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda service: client))
    monkeypatch.setattr(aws, "session", lambda region: None)
    monkeypatch.setattr(aws, "account_id", lambda clients, profile: "123456789012")
    monkeypatch.setattr(
        aws,
        "storage",
        lambda clients, profile, account: S3ArtifactStore(client, s3_prefix=profile.s3_prefix),
    )
    return client


CLOUD = """
project_name: demo
profiles:
  local: {backend: local}
  cloud:
    backend: sagemaker
    region: us-east-1
    role_arn: arn:aws:iam::123456789012:role/Training
    s3_prefix: s3://models/PREFIX
    image: cpu
    instance_type: ml.m5.large
    instance_count: 1
    timeout_seconds: 300
    max_concurrent_jobs: 1
"""


def test_a_project_with_a_bucket_saves_and_trains_from_s3(tmp_path, bucket, monkeypatch):
    monkeypatch.setenv("ML_CACHE_DIR", os.environ.get("ML_TEST_CACHE", str(tmp_path / "cache")))
    script = """
import pandas as pd

def prepare(price_max: float = 9.0):
    rows = pd.DataFrame({"price": [float(i % 7) for i in range(40)], "stock": range(40)})
    rows["row_id"] = [f"r{i:02}" for i in range(40)]
    rows["partition"] = ["train"] * 24 + ["validation"] * 8 + ["test"] * 8
    return rows[rows["price"] <= price_max].assign(label=rows["price"] * 2 + 1)
"""
    root = write_project(
        tmp_path / "units",
        script,
        config("mae", "regression", {"name": "linear_regression"}, "mae"),
        config("rmse", "regression", {"name": "linear_regression"}, "rmse"),
    )
    prefix = uuid4().hex  # The test cache outlives this test.
    (root / "mlproject.yaml").write_text(CLOUD.replace("PREFIX", prefix))
    source = prepare(root)
    assert prepare(root, "--price-max", "50") == source
    uri = source["uri"]
    folder = uri.removeprefix("s3://models/").removesuffix("rows.parquet")
    assert source == {"uri": uri} and folder.startswith(f"{prefix}/datasets/dataset_")
    assert not (root / "dataset.duckdb").exists()
    # The rows are saved once, with a record of both preparations.
    records = [json.loads(v) for k, v in bucket.objects.items() if k.endswith(".json")]
    assert set(bucket.objects) >= {folder + "rows.parquet"} and len(bucket.objects) == 3
    assert [r["parameters"] for r in records] == [{"price_max": 9.0}, {"price_max": 50.0}]
    assert all(r["script"] == script and r["created_at"] for r in records)

    use(root, source, "mae", "rmse")
    trained = [ml.run(name, project=root) for name in ("mae", "rmse")]
    assert bucket.downloads == [folder + "rows.parquet"]
    plan = ml.inspect_run(trained[0].run_id, project=root)["plan"]
    assert plan["dataset_uri"] == uri
    assert {k: len(v) for k, v in plan["partitions"]["partitions"].items()} == {
        "train": 24,
        "validation": 8,
        "test": 8,
    }
    # A replay needs only the run, even when the config moved on and the cache is empty.
    use(root, {"uri": "s3://models/other/rows.parquet"}, "mae")
    cached = Path(plan["dataset"]["uri"])
    cached.unlink()
    replayed = ml.run("mae", project=root, task="evaluate", source_run_id=trained[0].run_id)
    assert replayed.metrics == trained[0].metrics
    assert cached.is_file()


def test_s3_source_must_be_one_file(tmp_path, bucket, monkeypatch):
    monkeypatch.setenv("ML_CACHE_DIR", str(tmp_path / "cache"))
    body = config("mae", "regression", {"name": "linear_regression"}, "mae")
    root = write_project(tmp_path / "units", "", body)
    use(root, {"uri": "s3://models/rows"}, "mae")
    with pytest.raises(FileNotFoundError, match="s3://models/rows"):
        ml.run("mae", project=root)
    bucket.objects = {"rows/a.parquet": b"1", "rows/b.parquet": b"2"}
    with pytest.raises(ValueError, match="one Parquet file"):
        ml.run("mae", project=root)

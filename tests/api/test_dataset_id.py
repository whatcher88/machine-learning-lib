"""Prepare once, train several configs and chain models across project folders."""

import json
import os
from contextlib import redirect_stdout
from io import StringIO
from shutil import copytree

import duckdb
import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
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


def config(name, problem, estimator, metric, **dataset):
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


def write_project(root, script, *configs):
    (root / "templates").mkdir(parents=True)
    # Both folders share a project name, as the PC Factory models do.
    (root / "mlproject.yaml").write_text("project_name: demo\nprofiles: {local: {backend: local}}\n")
    (root / "dataset.py").write_text(script)
    for body in configs:
        (root / f"templates/{body['model_name']}.yaml").write_text(yaml.safe_dump(body))
    return root


def prepare(root, *options):
    """Return the ID that the terminal command prints."""
    with redirect_stdout(StringIO()) as output:
        assert main(["task", "prepare", "--project", str(root), *options]) == 0
    return json.loads(output.getvalue())["dataset_id"]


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
        dataset = prepare(first, "--uri", uri)
        upstream = ml.run("sells", project=first, dataset_id=dataset)
        model = f"../first/{upstream.run_id}"
        ids = [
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
            "ids": ids,
        }


def test_model_from_another_folder_chooses_the_rows(chain):
    rows = pd.read_parquet(chain["uri"]).set_index("row_id", drop=False)
    with ml.load(chain["upstream"].model_uri, project=chain["first"]) as own:
        chance = own.predict(rows).probability
    with ml.load(chain["model"], project=chain["second"]) as other:
        pd.testing.assert_series_equal(other.predict(rows).probability, chance)
    with duckdb.connect(str(chain["second"] / "dataset.duckdb"), read_only=True) as db:
        for dataset_id, cutoff in zip(chain["ids"], (0.3, 0.6), strict=True):
            saved = db.execute(f"SELECT row_id FROM {dataset_id}").fetchall()
            assert [row_id for (row_id,) in saved] == list(rows.index[chance >= cutoff])
    assert chain["ids"][0] != chain["ids"][1]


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
    second, dataset_id = chain["second"], chain["ids"][0]
    # Training needs neither the source files nor the earlier model.
    hidden = chain["first"].rename(chain["root"] / "hidden")
    source = chain["root"] / "rows.parquet"
    source.rename(chain["root"] / "hidden.parquet")
    try:
        runs = {}
        for model in ("mae", "rmse"):
            args = [model, "--project", str(second), "--dataset-id", dataset_id, "--json"]
            assert main(["validate", *args]) == 0
            capsys.readouterr()
            assert main(["run", *args]) == 0
            runs[model] = json.loads(capsys.readouterr().out)["run_id"]
    finally:
        hidden.rename(chain["first"])
        (chain["root"] / "hidden.parquet").rename(source)

    plans = [ml.inspect_run(run_id, project=second)["plan"] for run_id in runs.values()]
    assert [plan["dataset_id"] for plan in plans] == [dataset_id] * 2
    assert plans[0]["partitions"] == plans[1]["partitions"]
    with duckdb.connect(str(second / "dataset.duckdb"), read_only=True) as db:
        saved = db.execute(f"SELECT partition, row_id FROM {dataset_id}").fetchall()
    assert plans[0]["partitions"]["partitions"] == {
        name: [row_id for partition, row_id in saved if partition == name]
        for name in ("train", "validation", "test")
    }


def test_evaluate_reads_the_dataset_of_its_run(chain):
    second, (dataset_id, other) = chain["second"], chain["ids"]
    trained = ml.run("mae", project=second, dataset_id=dataset_id)
    exported = ml.export(trained.run_id, project=second)
    for source in ({"source": trained.run_id}, {"source": str(exported)},
                   {"source_run_id": trained.run_id}):
        for requested in (None, dataset_id):
            scored = ml.run(
                "mae", project=second, task="evaluate", dataset_id=requested, **source
            )
            assert scored.metrics == trained.metrics
            plan = ml.inspect_run(scored.run_id, project=second)["plan"]
            assert plan["dataset_id"] == dataset_id
        with pytest.raises(ValueError, match=f"{dataset_id}.*not {other}"):
            ml.run("mae", project=second, task="evaluate", dataset_id=other, **source)


def test_evaluate_a_model_that_two_datasets_share(chain):
    # Only the test rows differ, so both runs save exactly the same model file.
    second, rows = chain["second"], pd.read_parquet(chain["uri"])
    rows.loc[rows["partition"] == "test", "units"] += 1
    rows.to_parquet(chain["root"] / "other.parquet", index=False)
    options = ["--first-model", chain["model"], "--chance-min", "0.3"]
    other = prepare(second, "--uri", str(chain["root"] / "other.parquet"), *options)
    ids = [chain["ids"][0], other]
    runs = [ml.run("mae", project=second, dataset_id=dataset_id) for dataset_id in ids]
    assert len({run.artifacts["model"].sha256 for run in runs}) == 1
    assert runs[0].metrics != runs[1].metrics

    def score(source, dataset_id=None):
        return ml.run(
            "mae", project=second, task="evaluate", source=source, dataset_id=dataset_id
        ).metrics

    for run, dataset_id in zip(runs, ids, strict=True):
        assert score(run.run_id) == score(run.model_uri) == run.metrics
    exported = str(ml.export(runs[0].run_id, project=second))
    with pytest.raises(ValueError, match="--dataset-id"):
        score(exported)
    assert [score(exported, dataset_id) for dataset_id in ids] == [run.metrics for run in runs]


def test_config_with_its_own_source_is_unchanged(chain):
    second = chain["second"]
    with duckdb.connect(str(second / "dataset.duckdb")) as db:
        db.execute(
            "CREATE OR REPLACE TABLE own_rows AS SELECT * FROM read_parquet(?)", [chain["uri"]]
        )
    trained = ml.run("own", project=second)
    plan = ml.inspect_run(trained.run_id, project=second)["plan"]
    assert "dataset_id" not in plan
    scored = ml.run("own", project=second, task="evaluate", source=trained.run_id)
    assert scored.metrics == trained.metrics
    with pytest.raises(ValueError, match="not trained on a saved dataset"):
        ml.run("own", project=second, task="evaluate", source=trained.run_id,
               dataset_id=chain["ids"][0])


def test_leaderboard_reference_reads_the_same_dataset(chain):
    second, dataset_id = chain["second"], chain["ids"][0]
    (second / "leaderboards").mkdir()
    (second / "leaderboards/units.yaml").write_text(yaml.safe_dump(BOARD))
    for seed, name in enumerate(("reference", "challenger")):
        body = config(name, "regression", {"name": "linear_regression"}, "mae")
        body["trainer"]["seed"] = seed
        body["leaderboard"] = {"name": "units"}
        (second / f"templates/{name}.yaml").write_text(yaml.safe_dump(body))
    runs = [
        ml.run(name, project=second, dataset_id=dataset_id).run_id
        for name in ("reference", "challenger")
    ]
    board = ml.leaderboard("units", project=second)
    assert {row["run_id"] for row in board["entries"] if row["rank"]} == set(runs)

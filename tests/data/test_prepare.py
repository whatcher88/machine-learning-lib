"""ml task prepare runs dataset.py with terminal options and saves checked rows."""

import json
import os

import duckdb
import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.cli import main
from machine_learning_lib.config import ConfigError, open_project

SCRIPT = '''
import machine_learning_lib as ml


def prepare(uri: str, units_min: int = 2, price_max: float = 9.5,
            shuffle: bool = False, store: str | None = None):
    """Rows that sold enough units."""
    print("reading", uri)
    rows = ml.read_parquet(uri)
    rows["row_id"] = rows["day"].dt.strftime("%Y-%m-%d") + "/" + rows["store"]
    rows = rows.set_index("row_id", drop=False)
    keep = (rows["units"] >= units_min) & (rows["price"] <= price_max)
    if store:
        keep &= rows["store"] == store
    rows = rows[keep].assign(label=rows["units"].astype(float))
    return rows.sample(frac=1) if shuffle else rows
'''

CONFIG = {
    "model_name": "mae",
    "profile": "local",
    "problem": "regression",
    "dataset": {"features": ["price", "stock"]},
    "pipeline": {"estimator": {"name": "linear_regression"}},
    "trainer": {"seed": 1, "strategy": {"optimize": "mae"}},
    "evaluation": {"metrics": [{"name": "mae"}]},
}


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "regressor"
    (root / "templates").mkdir(parents=True)
    (root / "mlproject.yaml").write_text(
        "project_name: demo\nprofiles: {local: {backend: local}}\n"
    )
    (root / "dataset.py").write_text(SCRIPT)
    (root / "templates/mae.yaml").write_text(yaml.safe_dump(CONFIG))
    pd.DataFrame(
        {
            "day": pd.date_range("2025-12-01", periods=12).repeat(2).date,
            "store": ["1", "2"] * 12,
            "price": [2.0, 9.0, 4.0, 7.0] * 6,
            "stock": range(24),
            "units": [1, 2, 3, 4, 5, 6] * 4,
            "note": pd.Series([None] * 24, dtype="string"),
            "partition": ["train"] * 12 + ["validation"] * 6 + ["test"] * 6,
        }
    ).to_parquet(tmp_path / "rows.parquet", index=False)
    return root


@pytest.fixture
def prepare(project, capsys):
    def prepare(*options):
        uri = str(project.parent / "rows.parquet")
        code = main(["task", "prepare", "--project", str(project), "--uri", uri, *options])
        output = capsys.readouterr()
        assert code == 0, output.err
        return json.loads(output.out)

    return prepare


@pytest.fixture
def refuse(project, capsys):
    """Return the error of a script whose prepare() ends with this expression."""

    def refuse(result):
        (project / "dataset.py").write_text(
            f"""
import pandas as pd
rows = pd.DataFrame({{
    "row_id": ["a", "b", "c"], "partition": ["train", "validation", "test"],
    "label": [1.0, 2.0, 3.0],
}})
def prepare():
    return {result}
"""
        )
        assert main(["task", "prepare", "--project", str(project)]) == 2
        assert not (project / "dataset.duckdb").exists()
        return capsys.readouterr().err

    return refuse


def query(project, sql, *parameters):
    with duckdb.connect(str(project / "dataset.duckdb"), read_only=True) as db:
        return db.execute(sql, parameters).fetchall()


def test_saves_rows_with_parameters_script_and_date(project, prepare):
    result = prepare("--units-min", "3")
    dataset_id = result["dataset_id"]
    assert result["rows"] == {"train": 8, "validation": 4, "test": 4}
    rows = query(project, f"SELECT row_id, partition, label, store FROM {dataset_id}")
    assert len(rows) == 16
    assert rows == sorted(rows)
    assert rows[0] == ("2025-12-02/1", "train", 3.0, "1")
    ((saved, script, recent),) = query(
        project,
        "SELECT parameters, script, created_at > now() - INTERVAL 1 HOUR "
        "FROM saved_datasets WHERE dataset_id = ?",
        dataset_id,
    )
    assert json.loads(saved) == result["parameters"] == {
        "uri": str(project.parent / "rows.parquet"),
        "units_min": 3,
        "price_max": 9.5,
        "shuffle": False,
        "store": None,
    }
    assert script == SCRIPT
    assert recent


def test_same_rows_give_the_same_id(project, prepare):
    first = prepare()
    again = prepare("--shuffle", "--price-max", "100")
    assert again["dataset_id"] == first["dataset_id"]
    # Both preparations stay on record, because their parameters differ.
    saved = query(project, "SELECT dataset_id, parameters->>'price_max' FROM saved_datasets")
    assert saved == [(first["dataset_id"], "9.5"), (first["dataset_id"], "100.0")]
    assert query(project, f"SELECT count(*) FROM {first['dataset_id']}") == [(20,)]


def test_another_cutoff_makes_another_dataset(project, prepare):
    small, large = prepare("--units-min", "5"), prepare("--store", "2", "--no-shuffle")
    assert small["dataset_id"] != large["dataset_id"]
    assert query(project, f"SELECT min(label) FROM {small['dataset_id']}") == [(5.0,)]
    assert query(project, f"SELECT DISTINCT store FROM {large['dataset_id']}") == [("2",)]


def test_column_types_survive(project, prepare):
    dataset_id = prepare()["dataset_id"]
    types = dict(
        query(
            project,
            "SELECT column_name, data_type FROM duckdb_columns() WHERE table_name = ?",
            dataset_id,
        )
    )
    assert types["day"] == "DATE"
    assert types["note"] == types["store"] == "VARCHAR"
    assert types["stock"] == "BIGINT"
    assert types["price"] == "DOUBLE"


def test_other_tables_in_the_file_are_kept(project, prepare):
    with duckdb.connect(str(project / "dataset.duckdb")) as db:
        db.execute("CREATE TABLE observations AS SELECT 7 AS units")
    prepare()
    assert query(project, "FROM observations") == [(7,)]


@pytest.mark.parametrize(
    ("result", "message"),
    [
        ("rows.drop(columns='row_id')", "row_id"),
        ("rows.drop(columns='partition')", "partition"),
        ("rows.drop(columns='label')", "label"),
        ("rows.assign(row_id=['a', 'b', 'a'])", "repeated row_id.*a"),
        ("rows.assign(row_id=['a', None, 'c'])", "1 rows with an empty row_id"),
        ("rows.assign(row_id=['a', '', 'c'])", "1 rows with an empty row_id"),
        ("rows.assign(label=[1.0, None, None])", "2 rows with an empty label"),
        ("rows.assign(partition=['train', None, 'test'])", "1 rows with an empty partition"),
        ("rows.assign(partition=['train', 'dev', 'test'])", "train, validation or test.*dev"),
        ("rows.iloc[:0]", "no rows"),
        ("rows.to_dict()", "DataFrame"),
    ],
)
def test_invalid_rows_are_not_saved(refuse, result, message):
    error = refuse(result)
    assert pd.Series([error]).str.contains(message, regex=True).all(), error


def test_options_come_from_the_function(project, capsys):
    command = ["task", "prepare", "--project", str(project)]
    with pytest.raises(SystemExit):
        main([*command, "--help"])
    usage = capsys.readouterr().out
    assert "Rows that sold enough units." in usage
    for option in ("--uri", "--units-min", "--price-max", "--no-shuffle", "--store"):
        assert option in usage
    for bad, message in (
        ([], "required: --uri"),
        (["--uri", "x", "--units", "3"], "unrecognized arguments: --units"),
        (["--uri", "x", "--units-min", "many"], "invalid int value"),
        (["--uri", "x", "--profile", "sagemaker"], "unrecognized arguments: --profile"),
    ):
        with pytest.raises(SystemExit):
            main([*command, *bad])
        assert message in capsys.readouterr().err


def test_help_shows_the_description_of_the_script(project, capsys):
    (project / "dataset.py").write_text('"""Rows for the units model."""\ndef prepare(): pass\n')
    with pytest.raises(SystemExit):
        main(["task", "prepare", "--project", str(project), "--help"])
    assert "Rows for the units model." in capsys.readouterr().out


def test_other_commands_still_refuse_unknown_options(project, capsys):
    with pytest.raises(SystemExit):
        main(["components", "--project", str(project), "--units-min", "3"])
    assert "unrecognized arguments: --units-min 3" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("signature", "message"),
    [
        ("days: list", "days"),
        ("days", "days"),
        ("**days: int", "days"),
        ("project: str", "project"),
    ],
)
def test_unsupported_parameters(project, capsys, signature, message):
    (project / "dataset.py").write_text(f"def prepare({signature}): pass\n")
    assert main(["task", "prepare", "--project", str(project)]) == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("script", [None, "rows = 1\n"])
def test_project_without_a_prepare_function(project, capsys, script):
    (project / "dataset.py").unlink()
    if script:
        (project / "dataset.py").write_text(script)
    assert main(["task", "prepare", "--project", str(project)]) == 2
    error = capsys.readouterr().err
    assert "dataset.py" in error and "prepare()" in error


def test_script_belongs_to_the_selected_project(project, tmp_path, monkeypatch, refuse):
    monkeypatch.setenv("ML_PROJECT", str(tmp_path))
    # The error quotes the folder that ml.project() found while the script ran.
    root = "str(__import__('machine_learning_lib').project().root)"
    assert str(project) in refuse(f"rows.assign(partition={root})")
    assert os.environ["ML_PROJECT"] == str(tmp_path)


def test_config_with_only_features_reads_the_saved_partitions(project, prepare):
    dataset_id = prepare()["dataset_id"]
    resolution = open_project(project).plan("mae", dataset_id=dataset_id)
    data = ml.load_dataset(resolution.request.dataset)
    saved = query(project, f"SELECT partition, row_id, label FROM {dataset_id}")
    for name, batch in data.batches.items():
        expected = [(row_id, label) for partition, row_id, label in saved if partition == name]
        assert list(batch.y.items()) == expected
        assert list(batch.X) == ["price", "stock"]
    assert list(data.batches) == ["train", "validation", "test"]


def test_another_saved_dataset_does_not_change_the_first(project, prepare):
    dataset_id = prepare()["dataset_id"]
    spec = open_project(project).plan("mae", dataset_id=dataset_id).request.dataset
    before = ml.load_dataset(spec).snapshot_digest
    other = prepare("--units-min", "5")["dataset_id"]
    assert ml.load_dataset(spec).snapshot_digest == before
    spec = open_project(project).plan("mae", dataset_id=other).request.dataset
    assert ml.load_dataset(spec).snapshot_digest != before


@pytest.mark.parametrize(
    ("problem", "estimator", "labels"),
    [
        ("binary", "logistic_regression", [True, False]),
        ("binary", "logistic_regression", [1, 0]),
        ("multiclass", "random_forest_classifier", [1, 2, 3]),
    ],
)
def test_label_follows_the_problem(project, capsys, problem, estimator, labels):
    (project / "dataset.py").write_text(
        f"""
import pandas as pd
def prepare():
    rows = pd.DataFrame({{"label": {labels} * 3, "price": 1.5, "stock": 2}})
    return rows.assign(row_id=rows.index.astype(str), partition="train")
"""
    )
    assert main(["task", "prepare", "--project", str(project)]) == 0
    dataset_id = json.loads(capsys.readouterr().out)["dataset_id"]
    metric = {"binary": "roc_auc", "multiclass": "log_loss"}[problem]
    config = {
        **CONFIG,
        "problem": problem,
        "pipeline": {"estimator": {"name": estimator}},
        "trainer": {"seed": 1, "strategy": {"optimize": metric}},
        "evaluation": {"metrics": [{"name": metric}]},
    }
    (project / "templates/mae.yaml").write_text(yaml.safe_dump(config))
    spec = open_project(project).plan("mae", dataset_id=dataset_id).request.dataset
    data = ml.load_dataset(spec)
    # Only the partitions that the dataset has are defined.
    assert list(data.batches) == ["train"]
    assert data.train.y.tolist() == labels * 3


def test_dataset_id_errors(project, prepare):
    dataset_id = prepare()["dataset_id"]
    handle = open_project(project)
    with pytest.raises(ValueError, match="Unknown dataset ID 'dataset_0'"):
        handle.plan("mae", dataset_id="dataset_0")
    with pytest.raises(ConfigError, match="mae.yaml.*dataset.source.*--dataset-id"):
        handle.plan("mae")
    own = {"source": {"uri": "rows.parquet"}, "split": {"method": "random"}}
    for name, value in own.items():
        config = {**CONFIG, "dataset": {**CONFIG["dataset"], name: value}}
        (project / "templates/mae.yaml").write_text(yaml.safe_dump(config))
        with pytest.raises(ConfigError, match=f"mae.yaml.*dataset.{name}.*--dataset-id"):
            handle.plan("mae", dataset_id=dataset_id)
    (project / "templates/mae.yaml").write_text(yaml.safe_dump(CONFIG))
    (project / "dataset.duckdb").unlink()
    with pytest.raises(ValueError, match="Unknown dataset ID"):
        handle.plan("mae", dataset_id=dataset_id)

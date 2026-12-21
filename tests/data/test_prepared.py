"""Prepared data has one contract for native Python, project YAML and selective reads."""

from copy import deepcopy
from dataclasses import asdict
from datetime import date

import pandas as pd
import pytest
import yaml

import machine_learning_lib as ml
from machine_learning_lib.config import ConfigError, open_project
from machine_learning_lib.data.sources import Snapshot
from machine_learning_lib.pipeline import load_pipeline
from machine_learning_lib.pipeline.estimators.sklearn import LogisticRegression
from machine_learning_lib.pipeline.postprocessors import Threshold


@pytest.fixture
def rows():
    return pd.DataFrame(
        {
            "day": pd.date_range("2026-01-01", periods=20).date,
            "store": "North",
            "product": ["A", "B"] * 10,
            "price": [4.5, 6.5] * 10,
            "stock": [3, 2] * 10,
            "sales": [2, 4] * 10,
            "region": "East",
            "fit_weight": 2.0,
            "score_weight": 3.0,
            "partition": ["train"] * 12 + ["validation"] * 4 + ["test"] * 4,
        }
    )


@pytest.fixture
def config():
    return ml.DatasetConfig(
        source=ml.Source(
            name="frame", train="day < '2026-01-17'", test="day >= '2026-01-17'"
        ),
        key=["day", "store", "product"],
        features=["price", "stock"],
        label=ml.Label(definition="sales > stock", dtype="bool"),
        context=["region", "sales"],
        filters=["price > 0"],
        split=ml.Split(
            method="time_based", time_col="day", validation_start="2026-01-13"
        ),
    )


@pytest.mark.parametrize(
    "split",
    [
        {"method": "time_based", "time_col": "day", "validation_start": "2026-01-13"},
        {"method": "random", "validation_size": 0.25, "seed": 41},
        {
            "method": "grouped",
            "validation_size": 0.5,
            "group_column": "product",
            "seed": 42,
        },
        {"method": "stratified", "validation_size": 0.25, "seed": 42},
        {"method": "preassigned", "validation_condition": "partition == 'validation'"},
    ],
)
def test_each_read_matches_full_load(config, rows, split):
    config.split = ml.Split(**split)
    config.source.rows = rows
    full = ml.load_dataset(config)
    assert isinstance(full, ml.Dataset)
    assert list(full.batches) == ["train", "validation", "test"]
    train = full.train
    assert isinstance(train.keys, pd.MultiIndex)
    assert train.keys.names == config.key
    assert list(train.X) == ["price", "stock"]
    assert train.y.dtype == bool
    assert train.y.equals((train.context.sales > train.X.stock).rename("sales > stock"))
    assert full.validation.keys.intersection(train.keys).empty
    assert len(full.test.X) == 4
    partial = ml.load_dataset(config, partitions="train")
    replayed = ml.load_dataset(
        config, partitions="train", replay=partial.manifest
    ).train
    assert replayed.keys.equals(train.keys)
    config.source.rows = rows.sample(frac=1, random_state=8)
    for role, expected in full.batches.items():
        selected = ml.load_dataset(config, partitions=role)
        assert isinstance(selected, ml.Dataset)
        assert list(selected.batches) == list(selected.manifest.partitions) == [role]
        actual = selected.batches[role]
        pd.testing.assert_frame_equal(expected.X, actual.X)
        pd.testing.assert_series_equal(expected.y, actual.y)
        pd.testing.assert_frame_equal(expected.context, actual.context)


def test_only_selected_features_are_read(config, rows, monkeypatch):
    original = Snapshot.read
    counts = []

    def track(self, fields, **kwargs):
        assert fields != "*"
        result = original(self, fields, **kwargs)
        if "stock" in result:
            counts.append(len(result))
        return result

    monkeypatch.setattr(Snapshot, "read", track)
    config.source.rows = rows
    for role in ("train", "validation", "test"):
        ml.load_dataset(config, partitions=role)
    assert counts == [12, 4, 4]
    chosen = ml.load_dataset(config, partitions=["train", "validation"])
    assert counts == [12, 4, 4, 16]
    assert [len(part.X) for part in chosen.batches.values()] == [12, 4]
    config.source.rows = None
    assert (
        set(chosen.batches)
        == set(chosen.manifest.partitions)
        == {"train", "validation"}
    )
    without_test = rows.iloc[:16]
    assert (
        len(ml.load_dataset(config, partitions="train", frame=without_test).train.X)
        == 12
    )
    assert (
        len(ml.load_dataset(config, partitions="test", frame=rows.iloc[16:]).test.X)
        == 4
    )
    rows.loc[16:, "sales"] = None
    replay = ml.load_dataset(
        config, partitions=["train", "validation"], frame=rows, replay=chosen.manifest
    )
    assert chosen.membership_digest == replay.membership_digest
    with pytest.raises(ValueError, match="Missing values"):
        ml.load_dataset(config, frame=rows)


@pytest.mark.parametrize(
    ("assignments", "counts"),
    [
        ({}, {"train": 20}),
        ({"train": "partition == 'train'"}, {"train": 12}),
        ({"test": "partition == 'test'"}, {"train": 16, "test": 4}),
        ({"validation": "partition == 'validation'"}, {"train": 16, "validation": 4}),
        (
            {"test": "partition == 'test'", "validation": "partition == 'validation'"},
            {"train": 12, "validation": 4, "test": 4},
        ),
    ],
)
def test_optional_assignments_and_embedded_frame(config, rows, assignments, counts):
    config.source = ml.Source(rows=rows, **assignments)
    config.split = None
    data = ml.load_dataset(config)
    assert {k: len(v.keys) for k, v in data.batches.items()} == counts
    assert list(data.batches) == list(counts)
    assert len(data.manifest.outside) == len(rows) - sum(counts.values())
    assert data.training_data().validation is data.batches.get("validation")
    assert "rows" not in config.model_dump()["source"]
    if "test" not in counts:
        with pytest.raises(ValueError, match="No test partition"):
            ml.load_dataset(config, partitions="test")


def test_omitted_train_is_the_filtered_remainder(config, rows):
    rows.loc[0, "price"] = 0
    rows.loc[1, "partition"] = None
    config.source = ml.Source(
        rows=rows,
        validation="partition == 'validation'",
        test="partition == 'test'",
    )
    full = ml.load_dataset(config)
    assert list(full.train.keys.get_level_values("day")) == rows.day.iloc[1:12].tolist()
    assert full.manifest.outside == ()
    assert len(full.manifest.filtered) == 1
    assert "pool" not in full.manifest.excluded_counts
    train_only = ml.load_dataset(config, partitions="train")
    assert train_only.train.keys.equals(full.train.keys)

    config.source.train = "partition == 'train'"
    limited = ml.load_dataset(config)
    assert limited.manifest.outside == (full.train.keys[0],)
    assert limited.train.keys.equals(full.train.keys[1:])
    assert limited.validation.keys.equals(full.validation.keys)
    assert limited.test.keys.equals(full.test.keys)


def test_old_exclusion_count_replays_without_exposing_a_pool(config, rows):
    config.source.rows = rows
    config.split = ml.Split(method="random", validation_size=0.25)
    data = ml.load_dataset(config)
    old = asdict(data.manifest)
    counts = old["excluded_counts"]
    counts["pool"] = counts.pop("before_split")
    replayed = ml.load_dataset(config, replay=old)
    assert replayed.manifest == data.manifest


def test_explicit_validation_supersedes_split_without_dates(config, rows):
    config.key = ["id"]
    config.source = ml.Source(
        rows=rows.drop(columns="day").assign(id=range(20)),
        train="partition == 'train'",
        validation="partition == 'validation'",
        test="partition == 'test'",
    )
    full = ml.load_dataset(config)
    assert full.train.keys.tolist() == list(range(12))
    assert full.validation.keys.tolist() == list(range(12, 16))
    assert full.test.keys.tolist() == list(range(16, 20))
    for selection in (
        ["train", "validation"],
        ["test", "train"],
        ["validation", "test"],
        ["validation"],
        ["test", "validation", "train"],
    ):
        chosen = ml.load_dataset(config, partitions=selection)
        assert isinstance(chosen, ml.Dataset)
        assert set(chosen.batches) == set(chosen.manifest.partitions) == set(selection)
        for k in selection:
            pd.testing.assert_frame_equal(chosen.batches[k].X, full.batches[k].X)
            assert chosen.manifest.partitions[k] == full.manifest.partitions[k]
    config.source.train = "partition != 'test'"
    with pytest.raises(ValueError, match="overlap"):
        ml.load_dataset(config)


def test_no_test_holdout_and_folds(config, rows):
    config.source = ml.Source(rows=rows)
    holdout = ml.load_dataset(config, gap_days=2)
    assert len(holdout.train.keys) == 10
    assert len(holdout.validation.keys) == 8
    assert "test" not in holdout.batches
    cv = ml.load_dataset(config, cv={"folds": 2, "splitter": "forward_time"})
    assert cv.test is None
    assert cv.folds[-1].validation.keys[-1] == holdout.validation.keys[-1]


@pytest.mark.parametrize(
    "bad", [[], ["train", "train"], ["test", "missing"], ["train", "pool"]]
)
def test_invalid_selections(config, bad):
    with pytest.raises(ValueError, match="partition"):
        ml.load_dataset(config, partitions=bad)


def test_standalone_yaml_relative_paths_and_reader_inference(
    config, rows, tmp_path, monkeypatch
):
    rows.to_parquet(tmp_path / "rows.parquet", index=False)
    path = tmp_path / "snapshot.yaml"
    spec = config.model_dump(exclude_none=True)
    spec["source"] = {"uri": "rows.parquet", "test": "partition == 'test'"}
    path.write_text(yaml.safe_dump({"dataset": spec}))
    monkeypatch.chdir(tmp_path.parent)
    test = ml.load_dataset(str(path), partitions="test")
    assert isinstance(test, ml.Dataset)
    assert list(test.batches) == ["test"]
    assert len(test.test.keys) == 4
    assert isinstance(test.test.X, pd.DataFrame)
    full = ml.load_dataset(path)
    assert list(full.batches) == ["train", "validation", "test"]
    pd.testing.assert_frame_equal(full.test.X, test.test.X)
    path.write_text(yaml.safe_dump(spec))
    assert ml.DatasetConfig.from_yaml(path).source.name == "parquet"
    selected = ml.load_dataset(path, partitions=["validation", "train"])
    assert isinstance(selected, ml.Dataset)
    assert set(selected.manifest.partitions) == {"validation", "train"}
    assert "test" not in selected.batches
    pd.testing.assert_frame_equal(selected.train.X, full.train.X)
    pd.testing.assert_frame_equal(selected.validation.X, full.validation.X)


def test_selected_train_respects_calibration_and_gap(config, rows):
    full = ml.load_dataset(config, frame=rows, gap_days=2, calibration_days=2)
    train = ml.load_dataset(
        config, partitions="train", frame=rows, gap_days=2, calibration_days=2
    ).train
    assert train.keys.equals(full.train.keys)
    assert train.keys[-1][0] == date(2026, 1, 6)
    assert full.validation.keys[-1][0] == date(2026, 1, 14)
    assert len(full.batches["calibration"].X) == 2


def test_boolean_target_survives_fitting_and_reload(config, rows, memory_files):
    data = ml.load_dataset(config, frame=rows)
    recipe = ml.Pipeline(
        problem=ml.BinaryClassification(),
        estimator=LogisticRegression(),
        postprocessors=[Threshold()],
    )
    model = ml.Trainer(seed=42).fit(recipe, train_data=data.train).pipeline
    predictions = model.predict(data.test.X)
    assert predictions.fields["label"].dtype == bool
    pred = predictions.probability
    assert pred[data.test.y].min() > pred[~data.test.y].max()
    model.save(memory_files)
    restored = load_pipeline(memory_files)
    pd.testing.assert_frame_equal(
        restored.predict(data.test.X).fields, predictions.fields
    )


def test_sales_cutoff_and_historical_gaps_are_independent():
    days = pd.date_range("2025-08-01", "2025-10-31")
    rows = pd.DataFrame(
        {
            "day": days.date,
            "price": 10.0,
            "units_next_14d": 0,
            "label_available_on": (days + pd.Timedelta(days=14)).date,
        }
    )
    rows.loc[rows.day == date(2025, 10, 3), "label_available_on"] = date(2025, 11, 15)
    rows.loc[
        rows.day == date(2025, 10, 4), ["label_available_on", "units_next_14d"]
    ] = None
    sales = ml.DatasetConfig(
        source=ml.Source(
            name="frame", train="day < '2025-10-01'", test="day >= '2025-10-01'"
        ),
        key=["day"],
        features=["price"],
        label=ml.Label(definition="units_next_14d", dtype="int"),
        filters=["label_available_on <= '2025-11-14'"],
        split=ml.Split(
            method="time_based", time_col="day", validation_start="2025-09-01"
        ),
    )
    result = ml.load_dataset(sales, frame=rows, gap_days=14)
    assert result.train.keys.max() == date(2025, 8, 17)
    assert result.validation.keys.max() == date(2025, 9, 16)
    assert result.test.y.loc[date(2025, 10, 31)] == 0
    assert result.manifest.filtered == (date(2025, 10, 3), date(2025, 10, 4))


@pytest.mark.parametrize(
    ("expr", "dtype", "expected"),
    [
        ("sales", "int", [2, 4]),
        ("(sales - stock) * price / 2", "float", [-2.25, 6.5]),
        ("sales > stock and price < 8", "bool", [False, True]),
    ],
)
def test_typed_labels_and_parquet_projection(
    config, rows, tmp_path, expr, dtype, expected
):
    path = tmp_path / "rows.parquet"
    rows.assign(_ml_target="reserved").to_parquet(path, index=False)
    config.source = ml.Source(
        name="parquet", uri=path, train=config.source.train, test=config.source.test
    )
    config.label = ml.Label(definition=expr, dtype=dtype)
    test = ml.load_dataset(config, partitions="test").test
    assert test.y.tolist() == expected * 2
    assert (
        test.y.dtype.name == {"bool": "bool", "int": "int64", "float": "float64"}[dtype]
    )


@pytest.mark.parametrize(
    ("expr", "dtype"),
    [
        ("sales / 3", "int"),
        ("sales", "bool"),
        ("store", "float"),
        ("sales / 0", "float"),
        ("unknown", "int"),
        ("sum(sales)", "int"),
        ("sales.__class__", "float"),
        ("sales + 1; select 1", "int"),
    ],
)
def test_bad_labels_fail_before_fitting(config, rows, expr, dtype):
    config.label = ml.Label(definition=expr, dtype=dtype)
    with pytest.raises(ValueError):
        ml.load_dataset(config, frame=rows)


def test_reject_protected_columns_and_unknown_partition(config, rows):
    assert not hasattr(ml, "load_batch")
    with pytest.raises(ValueError, match="partition"):
        ml.load_dataset(config, partitions="pool")
    config.features.append("region")
    with pytest.raises(ValueError, match="evaluation-only"):
        ml.load_dataset(config, frame=rows)
    config.context = []
    config.features = ["sales"]
    config.label = ml.Label(definition="sales", dtype="int")
    with pytest.raises(ValueError, match="outcome"):
        ml.load_dataset(config, frame=rows)


@pytest.fixture
def prepared_project(tmp_path, config, rows):
    (tmp_path / "mlproject.yaml").write_text(
        "project_name: demo\nprofiles: {local: {backend: local}}\n"
    )
    path = tmp_path / "templates" / "demo.yaml"
    path.parent.mkdir()
    rows.to_parquet(tmp_path / "data.parquet", index=False)
    data = config.model_dump(exclude_none=True)
    data["source"].update(name="parquet", uri="data.parquet")
    path.write_text(
        yaml.safe_dump(
            {
                "model_name": "demo",
                "profile": "local",
                "problem": "binary",
                "dataset": data,
                "pipeline": {"estimator": {"name": "logistic_regression"}},
                "trainer": {
                    "seed": 42,
                    "strategy": {"optimize": "roc_auc"},
                    "weight_by": "fit_weight",
                },
                "evaluation": {
                    "metrics": [{"name": "roc_auc"}],
                    "weight_by": "score_weight",
                },
            }
        )
    )
    return open_project(tmp_path), path


def test_project_and_native_parity_and_plan_replay(config, rows, prepared_project):
    project, _ = prepared_project
    resolution = project.plan("demo")
    dataset = ml.load_dataset(resolution.request.dataset)
    native = ml.load_dataset(config, frame=rows)
    assert dataset.manifest == native.manifest
    pd.testing.assert_frame_equal(dataset.train.X, native.train.X)
    pd.testing.assert_series_equal(dataset.train.y, native.train.y)
    assert dataset.train.sample_weight.eq(2.0).all()
    assert dataset.test.sample_weight.eq(3.0).all()
    plan = resolution.execution_plan(dataset)
    assert "processors" not in plan["dataset"]
    assert project.restore_request(plan).dataset == resolution.request.dataset
    old = deepcopy(plan)
    old["dataset"]["processors"] = []
    assert project.restore_request(old).dataset == resolution.request.dataset
    old["dataset"]["processors"] = [{"name": "old"}]
    with pytest.raises(ValueError, match="original environment"):
        project.restore_request(old)
    old["dataset"]["processors"] = []
    old["components"]["dataset.processors.0.name"] = {"kind": "processor"}
    with pytest.raises(ValueError, match="original environment"):
        project.restore_request(old)


def test_project_yaml_resolves_root_and_keeps_validation_out_of_training(
    prepared_project,
):
    project, path = prepared_project
    doc = yaml.safe_load(path.read_text())
    doc["dataset"].pop("split")
    doc["dataset"]["source"] = {
        "uri": "data.parquet",
        "validation": "partition == 'validation'",
        "test": "partition == 'test'",
    }
    path.write_text(yaml.safe_dump(doc))
    full = ml.load_dataset(path)
    plan = project.plan("demo")
    resolved = ml.load_dataset(plan.request.dataset)
    assert full.membership_digest == resolved.membership_digest
    assert len(full.train.keys) == 12
    assert plan.execution_plan(resolved)["dataset"]["source"] == "parquet"
    (path.parent / "child.yaml").write_text(
        "extends: demo.yaml\ndataset: {features: [price]}\n"
    )
    child = ml.load_dataset(path.parent / "child.yaml", partitions="train")
    assert list(child.train.X) == ["price"]


@pytest.mark.parametrize("inherited", [False, True])
def test_removed_processor_reports_origin(prepared_project, inherited):
    project, path = prepared_project
    if inherited:
        (path.parent / "base.yaml").write_text("dataset: {processors: []}")
        path.write_text("extends: base.yaml\n" + path.read_text())
    else:
        path.write_text(
            path.read_text().replace("dataset:\n", "dataset:\n  processors: []\n")
        )
    with pytest.raises(ConfigError, match="dataset.processors.*upstream") as exc:
        project.plan("demo")
    assert ("base.yaml" if inherited else "demo.yaml") in str(exc.value)


@pytest.mark.parametrize(
    "field,column", [("outcomes", "sales"), ("inference_context", "region")]
)
def test_deprecated_columns_warn_and_preserve_legacy_binding(
    prepared_project, field, column
):
    project, path = prepared_project
    doc = yaml.safe_load(path.read_text())
    doc["dataset"][field] = [column]
    path.write_text(yaml.safe_dump(doc))
    with pytest.warns(DeprecationWarning, match=f"dataset.{field}"):
        request = project.resolve("demo")
    assert getattr(request.dataset, field) == (column,)


@pytest.mark.parametrize(
    ("parent", "child"),
    [
        ({"condition": "sales > 3"}, {"horizon_days": 0}),
        ({"definition": "sales > 3"}, {"dtype": "bool"}),
    ],
)
def test_labels_can_be_completed_by_child_templates(prepared_project, parent, child):
    project, path = prepared_project
    (path.parent / "base.yaml").write_text(
        yaml.safe_dump({"dataset": {"label": parent}})
    )
    doc = yaml.safe_load(path.read_text())
    doc["extends"] = "base.yaml"
    doc["dataset"]["label"] = child
    path.write_text(yaml.safe_dump(doc))
    target = ml.load_dataset(project.resolve("demo").dataset, partitions="test").test.y
    assert target.tolist() == [False, True] * 2

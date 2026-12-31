import json
from dataclasses import asdict, replace

import pytest
import yaml

from machine_learning_lib.config import (
    ConfigError,
    discover_project,
    open_project,
    resolve,
)
from machine_learning_lib.data import load_dataset
from machine_learning_lib.types import BoardSpec, TaskOptions

MODEL = "example.baseline"


def test_inherited_regression_with_column_steps(project):
    request = project.resolve("example.regression")
    assert request.dataset.label_column == "units"
    assert request.dataset.label_condition is None
    assert request.pipeline.estimator.name == "linear_regression"
    assert request.pipeline.estimator.parameters == {}
    assert request.pipeline.postprocessors == ()
    group, = request.pipeline.preprocessors
    assert group.columns == ("visits", "price")
    assert [s.name for s in group.steps] == ["imputer", "standard_scaler"]
    assert group.steps[0].parameters == {"strategy": "median"}


@pytest.mark.parametrize(("old", "new", "pattern"), [
    ("    condition: null", "", "dataset.label.column"),
    ("column: units", "column: null", "dataset.label.column"),
    ("name: linear_regression", "name: linear_regression\n    parameters: {fit_intercept: 1}",
     "fit_intercept"),
    ("[visits, price]", "[visits, units]", "preprocessors.0.columns.*units"),
    ("[visits, price]", "[price, price]", "preprocessors.0.columns.*price"),
    ("strategy: median", "strategy: bogus", "preprocessors.0.steps.0.parameters.strategy"),
])
def test_invalid_regression_template(project, old, new, pattern):
    path = project.templates / "example.regression.yaml"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ConfigError, match=pattern):
        project.resolve("example.regression")


def test_real_template_matches_contract(project, example_request, monkeypatch):
    monkeypatch.chdir(project.root / "src" / "example_ml")
    monkeypatch.delenv("ML_PROJECT", raising=False)
    plan = project.plan(MODEL, request_id=example_request.request_id)
    assert plan.request == example_request
    assert resolve(MODEL, task="train", request_id=example_request.request_id) == example_request
    assert plan.sources["trainer.seed"] == project.templates / "base.yaml"
    assert plan.sources["tasks.train.outputs.predictions"] == project.templates / f"{MODEL}.yaml"
    assert (
        plan.components["pipeline.postprocessors.0.name"].path
        == "example_ml.postprocessors.units.ExpectedUnits"
    )
    assert project.results_path == project.root / ".ml/results.duckdb"
    assert not project.results_path.parent.exists()


def test_discovery_precedence_and_candidates(example_project, monkeypatch):
    parent = example_project.parent
    nested = example_project / "src"
    marker = nested / "mlproject.yaml"
    marker.write_text("project_name: nested")
    monkeypatch.chdir(parent)
    monkeypatch.delenv("ML_PROJECT", raising=False)
    with pytest.raises(ConfigError, match="Candidates:.*example.*src"):
        discover_project()
    monkeypatch.chdir(nested / "example_ml")
    assert discover_project() == nested
    monkeypatch.setenv("ML_PROJECT", str(example_project))
    assert discover_project() == example_project
    assert discover_project(marker) == nested
    with pytest.raises(ConfigError, match="mlproject.yaml"):
        discover_project(parent)


def test_marker_relative_paths_and_profile_override(project, example_request, monkeypatch):
    marker = project.root / "mlproject.yaml"
    data = yaml.safe_load(marker.read_text())
    data["profiles"]["large"] = {"backend": "local", "workers": 4}
    data["templates"] = "specs/models"
    data["results"]["path"] = "runs/local.db"
    (project.root / "specs").mkdir()
    project.templates.rename(project.root / data["templates"])
    marker.write_text(yaml.safe_dump(data))
    monkeypatch.chdir(project.root.parent)
    bound = open_project(marker)
    assert bound.results_path == project.root / "runs/local.db"
    assert bound.resolve(MODEL, profile="large", request_id="request-001") == replace(
        example_request, profile="large", resources={"workers": 4}
    )
    assert bound.resolve(MODEL, request_id="request-001") == example_request


def test_diamond_and_source_order(project):
    base = project.templates / "base.yaml"
    sub = project.templates / "nested"
    sub.mkdir()
    left = sub / "left.yaml"
    left.write_text("extends: ../base.yaml\ntrainer: {seed: 10}\ndataset: {features: [visits]}\n")
    right = project.templates / "right.yaml"
    right.write_text("extends: ./base.yaml\npipeline: {estimator: {parameters: {C: 3}}}\n")
    child = project.templates / "child.yaml"
    child.write_text("""extends: [nested/left.yaml, right.yaml]
model_name: child
profile: local
dataset:
  source: {uri: other.parquet}
""")
    plan = project.plan("child")
    assert list(plan.parent_digests) == [base, left, right]
    assert plan.request.trainer.seed == 10
    assert plan.request.dataset.features == ("visits",)
    assert plan.request.dataset.uri == project.root / "other.parquet"
    assert plan.request.pipeline.estimator.parameters == {"C": 3.0}
    assert plan.sources["pipeline.estimator.parameters.C"] == right
    assert plan.sources["dataset.source.uri"] == child
    assert plan.sources["dataset.source.name"] == base


def test_task_profile_and_leaderboard_do_not_inherit(project):
    parent = project.templates / f"{MODEL}.yaml"
    with parent.open("a") as stream:
        stream.write("leaderboard: {name: private, enabled: true}\n")
    assert project.plan(MODEL).leaderboard.name == "private"
    child = project.templates / "child.yaml"
    child.write_text(f"extends: {MODEL}.yaml\nmodel_name: child\n")
    with pytest.raises(ConfigError, match="child.yaml.*profile.*missing"):
        project.resolve("child", profile="local")
    with child.open("a") as stream:
        stream.write("profile: local\n")
    plan = project.plan("child")
    assert plan.request.options == TaskOptions()
    assert plan.leaderboard is None
    assert "leaderboard" not in plan.sources
    assert "tasks" not in plan.sources


def test_only_selected_task_options_are_validated(project):
    path = project.templates / f"{MODEL}.yaml"
    with path.open("a") as stream:
        stream.write("  unknown_search: {trials: 4}\n")
    assert project.resolve(MODEL).options.outputs == {"predictions": True}
    with pytest.raises(ConfigError, match="unknown task 'unknown_search'.*train"):
        project.resolve(MODEL, task="unknown_search")
    with pytest.raises(ConfigError, match="nope.*local"):
        project.resolve(MODEL, profile="nope")


@pytest.mark.parametrize(
    ("patch", "pattern"),
    [
        ("extends: ./a.yaml", "cycle.*a.yaml.*b.yaml.*a.yaml"),
        ("extends: missing.yaml", "b.yaml.*missing.yaml"),
        ("extends: 4", "b.yaml.*extends.*4"),
        ("task: train", "b.yaml.*task.*train"),
        ("trainer: {seed: 1, seed: 2}", "b.yaml.*duplicate key 'seed'"),
        ("dataset: [", "b.yaml.*"),
        ("- foo", "b.yaml.*mapping"),
        ("trainer: {seed: true}", "b.yaml.*trainer.seed.*True"),
        ("pipeline: {estimator: false}", "b.yaml.*pipeline.estimator.*False"),
    ],
)
def test_invalid_partial_parent(project, patch, pattern):
    (project.templates / "a.yaml").write_text("extends: b.yaml\ntrainer: {seed: 42}")
    (project.templates / "b.yaml").write_text(patch)
    with pytest.raises(ConfigError, match=pattern):
        project.resolve("a")


@pytest.mark.parametrize(
    ("old", "new", "pattern"),
    [
        ("problem: binary", "problem: regression", "problem.*regression.*binary"),
        ("C: 1.0", "C: -1", "parameters.*C.*-1"),
        ("C: 1.0", "bad: 1", "parameters.*bad"),
        ("units_per_sale: 2.0", "units_per_sale: '2'", "postprocessors.0.parameters.*units_per_sale"),
        ("direction: min", "direction: max", "direction.*max.*min"),
        ("optimize: units_mae", "optimize: cost", "optimize.*cost.*units_mae"),
        ("context: [units]", "context: []", "metrics.0.name.*context.units"),
        ("features: [visits, price]", "features: [visits, visits]", "features.*distinct"),
        ("seed: 42", "seed: 42\n  sample_weight: units", "trainer.sample_weight"),
    ],
)
def test_invalid_inherited_recipe(project, old, new, pattern):
    path = project.templates / "base.yaml"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ConfigError, match=f"base.yaml.*{pattern}"):
        project.resolve(MODEL)


@pytest.mark.parametrize(
    ("old", "new", "pattern"),
    [
        ("score_on: test", "score_on: train", "tasks.train.score_on.*validation"),
        ("predictions: true", "predictions: 1", "outputs.predictions.*bool"),
        ("predictions: true", "fold_models: true", "fold_models.*predictions"),
        ("schema_version: 1", "schema_version: true", "schema_version.*True"),
    ],
)
def test_invalid_child_options(project, old, new, pattern):
    path = project.templates / f"{MODEL}.yaml"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ConfigError, match=pattern):
        project.resolve(MODEL)


def test_invalid_marker(project):
    path = project.root / "mlproject.yaml"
    path.write_text(path.read_text().replace("workers: 1", "workers: 0"))
    with pytest.raises(ConfigError, match="mlproject.yaml.*workers.*0"):
        open_project(project.root)


def test_fingerprints_distinguish_estimator_and_ignore_storage(project):
    def fingerprints(snapshot="snap"):
        return project.plan(MODEL).fingerprints(snapshot_digest=snapshot, membership_digest="keys")

    first = fingerprints()
    path = project.templates / "base.yaml"
    path.write_text(path.read_text().replace("data/rows.parquet", "copy.parquet"))
    assert fingerprints() == first
    path.write_text(path.read_text().replace("C: 1.0", "C: 2"))
    second = fingerprints()
    assert {key for key in first if first[key] != second[key]} == {"recipe", "run"}
    moved = fingerprints("different")
    assert {key for key in moved if moved[key] != second[key]} == {"membership", "run"}


def test_invalid_parameter_identifies_the_overriding_file(project):
    (project.templates / "override.yaml").write_text("""extends: example.baseline.yaml
profile: local
model_name: override
pipeline:
  estimator:
    parameters: {C: -3}
""")
    with pytest.raises(ConfigError, match="override.yaml.*pipeline.estimator.parameters.C.*-3.*greater"):
        project.resolve("override")


def test_a_saved_plan_brings_back_the_board(project):
    board = BoardSpec(
        name="units", version=1, uri="s3://example/rows.parquet", key=("row_id",), label="units",
        label_dtype="float", primary="rmse", test="part == 'test'", auxiliary=("bias", "wape"),
    )
    resolution = project.plan(MODEL)
    plan = resolution.execution_plan(load_dataset(resolution.request.dataset), package_digest="wheel")
    assert project.restore_request(plan, package_digest="wheel").board is None
    del plan["board"]  # A plan that was saved before the field.
    assert project.restore_request(plan, package_digest="wheel").board is None
    plan["board"] = json.loads(json.dumps(asdict(board)))
    assert project.restore_request(plan, package_digest="wheel").board == board


def test_plan_identity_and_scored_population(project):
    import json

    from machine_learning_lib.data import load_dataset

    before = project.plan(MODEL)
    path = project.templates / "base.yaml"
    path.write_text(path.read_text().replace("units > 0", "((units > 0))")
                    .replace("    parameters:\n      C: 1.0\n", ""))
    after = project.plan(MODEL)
    dataset = load_dataset(before.request.dataset)
    first = before.execution_plan(dataset, package_digest="wheel")
    second = after.execution_plan(dataset, package_digest="wheel")
    assert first["fingerprints"] == second["fingerprints"]
    assert first["components"]["pipeline.estimator.name"]["path"].endswith("LogisticRegression")
    assert first["partitions"]["partitions"]["train"] == dataset.training_data().train.keys.tolist()
    assert json.loads(json.dumps(second)) == second
    restored = project.restore_request(second, package_digest="wheel")
    assert restored.pipeline.estimator.parameters["C"] == 1.0
    assert restored.dataset == before.request.dataset
    assert project.build_pipeline(restored).problem == "binary"
    with pytest.raises(ValueError, match="identity"):
        project.restore_request(second, package_digest="other")

    def fingerprints(data):
        return before.execution_plan(data, package_digest="wheel")["fingerprints"]

    original = fingerprints(dataset)
    other_folds = fingerprints(load_dataset(before.request.dataset, inner_validation_days=1))
    assert other_folds["membership"] != original["membership"]
    assert other_folds["scoring"] == original["scoring"]
    scored = dataset.scoring_data("test")
    for change in ({"y": 1 - scored.y}, {"sample_weight": scored.y + 1},
                   {"context": scored.context.assign(units=scored.context.units + 1)}):
        changed = replace(dataset, batches={**dataset.batches, "test": replace(scored, **change)})
        assert fingerprints(changed)["scoring"] != original["scoring"]

"""A resolved plan names the concrete estimator. A family alias must be unambiguous."""

import pytest
import yaml

from machine_learning_lib import register
from machine_learning_lib.config import ConfigError
from machine_learning_lib.pipeline.estimators import sklearn
from machine_learning_lib.registry import Registry, RegistryError


@pytest.mark.parametrize("family", ["random_forest", "catboost", "xgboost", "lightgbm"])
def test_estimator_names_are_problem_specific(family):
    catalog = Registry()
    for problem, role in [
        ("binary", "classifier"),
        ("multiclass", "classifier"),
        ("regression", "regressor"),
    ]:
        assert catalog.estimator_name(family, problem) == f"{family}_{role}"
    with pytest.raises(RegistryError, match="Specify the problem"):
        catalog.lookup("estimator", family)
    with pytest.raises(RegistryError, match="ranking"):
        catalog.lookup("estimator", family, problem="ranking")


def test_duplicate_family_has_no_default_winner(monkeypatch):
    @register.estimator("second", family="random_forest")
    class Second(sklearn.LogisticRegression):
        pass

    monkeypatch.setattr(sklearn, "Second", Second, raising=False)
    with pytest.raises(RegistryError, match="Ambiguous.*random_forest.*binary"):
        Registry().components("estimator")


def test_name_cannot_shadow_a_family(monkeypatch):
    @register.estimator("random_forest")
    class Shadow(sklearn.LogisticRegression):
        pass

    monkeypatch.setattr(sklearn, "Shadow", Shadow, raising=False)
    with pytest.raises(RegistryError, match="conflicts with"):
        Registry().components("estimator")


def test_family_and_explicit_name_resolve_to_same_plan(project):
    path = project.templates / "base.yaml"
    doc = yaml.safe_load(path.read_text())

    def plan(name):
        doc["pipeline"]["estimator"] = {"name": name, "parameters": {"n_estimators": 3}}
        path.write_text(yaml.safe_dump(doc))
        return project.plan("example.baseline", request_id="forest")

    by_family = plan("random_forest")
    explicit = plan("random_forest_classifier")
    key = "pipeline.estimator.name"
    assert by_family.request == explicit.request
    assert by_family.request.pipeline.estimator.name == "random_forest_classifier"
    assert by_family.components[key].symbol is sklearn.RandomForestClassifier
    assert by_family.components[key].path.endswith(
        ".random_forest_classifier.RandomForestClassifier"
    )
    assert (
        type(project.build_pipeline(explicit.request).estimator) is sklearn.RandomForestClassifier
    )
    with pytest.raises(ConfigError, match="supports.*regression"):
        plan("random_forest_regressor")


@pytest.mark.parametrize(
    ("name", "parameters", "message"),
    [
        ("xgboost_classifier", {"eval_metric": "mae"}, "eval_metric"),
        ("ft_transformer", {"embedding_dim": 7, "num_heads": 2}, "num_heads"),
    ],
)
def test_cross_field_validation_before_fit(project, monkeypatch, name, parameters, message):
    from machine_learning_lib.registry import catalog

    original = catalog.find_spec
    monkeypatch.setattr(
        catalog,
        "find_spec",
        lambda module: True if module in ("torch", "xgboost") else original(module),
    )
    path = project.templates / "base.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["pipeline"]["estimator"] = {"name": name, "parameters": parameters}
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError, match="pipeline.estimator.parameters.*" + message):
        project.plan("example.baseline")


def test_prior_family_plan_only_accepts_exact_old_path(project):
    from machine_learning_lib.data import load_dataset

    base = project.templates / "base.yaml"
    recipe = yaml.safe_load(base.read_text())
    recipe["pipeline"]["estimator"] = {"name": "random_forest"}
    base.write_text(yaml.safe_dump(recipe))
    resolution = project.plan("example.baseline")
    plan = resolution.execution_plan(load_dataset(resolution.request.dataset), package_digest="old")
    entry = plan["components"]["pipeline.estimator.name"]
    entry.update(
        name="random_forest",
        path="machine_learning_lib.pipeline.estimators.sklearn.random_forest.RandomForest",
    )
    plan["pipeline"]["estimator"]["name"] = "random_forest"
    request = project.restore_request(plan, package_digest="old")
    assert isinstance(project.build_pipeline(request).estimator, sklearn.RandomForestClassifier)
    entry["path"] = "consumer.random_forest.RandomForest"
    with pytest.raises(ValueError, match="Unexpected component"):
        project.restore_request(plan, package_digest="old")


def test_catboost_loss_is_specific_to_regression(project, monkeypatch):
    from machine_learning_lib.registry import catalog

    original = catalog.find_spec
    monkeypatch.setattr(catalog, "find_spec", lambda name: True if name == "catboost" else original(name))
    path = project.templates / "example.regression.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["pipeline"]["estimator"] = {"name": "catboost", "parameters": {"loss_function": "mae"}}
    path.write_text(yaml.safe_dump(doc))
    request = project.resolve("example.regression")
    assert request.pipeline.estimator.parameters["loss_function"] == "mae"
    doc["pipeline"]["estimator"]["parameters"]["loss_function"] = "unknown"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError, match="loss_function"):
        project.resolve("example.regression")

    path = project.templates / "base.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["pipeline"]["estimator"] = {"name": "catboost", "parameters": {"loss_function": "mae"}}
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ConfigError, match="loss_function"):
        project.resolve("example.baseline")

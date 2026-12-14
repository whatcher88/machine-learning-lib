"""Prove a new family, a project transform and a custom class axis without library edits."""

import json
import sys
from hashlib import sha256
from importlib.metadata import version
from platform import python_version

import pandas as pd
import pytest
import yaml

from machine_learning_lib.artifacts import ArchiveWriter, build_wheel, verify_archive
from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.pipeline import archive_metadata
from machine_learning_lib.training import Trainer

ESTIMATOR = """
from machine_learning_lib import register
from machine_learning_lib.pipeline.estimators.sklearn import SklearnEstimator

@register.estimator("forest")
class Forest(SklearnEstimator):
    problem = "multiclass"

    def build_estimator(self, context):
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=5, random_state=context.seed)
"""
PREPROCESSOR = """
from machine_learning_lib import register, Preprocessor

@register.preprocessor("offset")
class Offset(Preprocessor):
    def __init__(self, config: dict[str, list[int]]):
        self.config = config

    def fit(self, X, y):
        self.state = float(X.iloc[:, 0].min()) + self.config["values"][0]
        return self

    def transform(self, X):
        return X - self.state
"""
METRIC = """
from machine_learning_lib import register

@register.metric("hit_rate", input="probabilities", direction="max")
def hit_rate(actual, predicted):
    return float(actual.eq(predicted.idxmax(axis=1)).mean())
"""


def export(root, category, source, symbol):
    folder = root / "src/example_ml" / category
    folder.mkdir()
    (folder / "component.py").write_text(source)
    (folder / "__init__.py").write_text(f"from .component import {symbol}\n")


def test_project_only_extension_round_trip(example_project, tmp_path, monkeypatch):
    export(example_project, "estimators", ESTIMATOR, "Forest")
    export(example_project, "preprocessors", PREPROCESSOR, "Offset")
    export(example_project, "metrics", METRIC, "hit_rate")
    path = example_project / "data/rows.parquet"
    rows = pd.read_parquet(path)
    rows["grade"] = (["low", "high", "mid"] * 5)[: len(rows)]
    rows["area"] = ["A", "B", None] * 4 + ["C", "D"]
    rows.to_parquet(path, index=False)
    (example_project / "templates/forest.yaml").write_text("""
extends: base.yaml
profile: local
model_name: forest
problem: multiclass
dataset:
  label: {condition: null, column: grade, classes: [mid, low, high]}
  features: [price, visits, area]
  context: []
pipeline:
  estimator: {name: forest}
  preprocessors:
    - columns: [price]
      steps: [{name: offset, parameters: {config: {values: [1]}}}]
    - columns: [area]
      steps: [{name: one_hot_encoder}]
  postprocessors: []
evaluation:
  metrics: [{name: hit_rate}]
trainer:
  strategy: {optimize: hit_rate, direction: max}
""")
    project = open_project(example_project)
    wheel = build_wheel(project.root, project.registry.package, cache_dir=tmp_path / "cache")
    wheel_path = tmp_path / wheel.filename
    wheel_path.write_bytes(wheel.data)
    monkeypatch.syspath_prepend(str(wheel_path))

    def unload():
        for key in list(sys.modules):
            if key.split(".")[0] == "example_ml":
                sys.modules.pop(key)

    try:
        request = project.resolve("forest")
        model = project.build_pipeline(request)
        other = project.build_pipeline(request)
        other.preprocessors[0].steps[0].config["values"][0] = 100
        component = request.pipeline.preprocessors[0].steps[0]
        assert component.parameters["config"]["values"] == [1]
        assert model.preprocessors[0].steps[0].config["values"] == [1]

        data = load_dataset(request.dataset)
        Trainer(request.trainer).fit_in_place(model, data.training_data().train)
        X = data.scoring_data("test").X
        result = model.predict(X)
        assert tuple(result.probabilities) == ("mid", "low", "high")
        assert result.keys.equals(X.index)
        assert result.probabilities.sum(axis=1).tolist() == pytest.approx([1.0] * len(X))
        assert model.output_schema.classes == tuple(result.probabilities)

        writer = ArchiveWriter()
        model.save(writer)
        lock = {
            "python": python_version(),
            "platform": sys.platform,
            "packages": {
                "machine-learning-lib": {
                    "version": version("machine-learning-lib"),
                    "sha256": "a" * 64,
                },
            },
        }
        archive = writer.finish(
            components_package=request.components_package,
            wheel=wheel,
            environment_lock=json.dumps(lock).encode(),
            **archive_metadata(model),
        )
        unload()
        verified = verify_archive(archive, trusted_sha256=sha256(archive).hexdigest())
        restored = open_project(example_project).load_pipeline(verified)
        assert "example_ml.metrics" not in sys.modules
        assert "example_ml.evaluators" not in sys.modules
        pd.testing.assert_frame_equal(restored.transform(X), model.transform(X), check_exact=True)
        pd.testing.assert_frame_equal(
            restored.predict_proba(X), result.probabilities, check_exact=True
        )
    finally:
        unload()


def test_builtin_only_training_and_scoring(example_project, memory_files):
    marker = example_project / "mlproject.yaml"
    data = yaml.safe_load(marker.read_text())
    del data["components"]
    marker.write_text(yaml.safe_dump(data))
    path = example_project / "templates/example.regression.yaml"
    with path.open("a") as stream:
        stream.write("evaluation: {metrics: [{name: mae}]}\ntrainer: {strategy: {optimize: mae}}\n")
    project = open_project(example_project)
    request = project.resolve("example.regression")
    data = load_dataset(request.dataset)
    model = project.build_pipeline(request)
    Trainer(request.trainer).fit_in_place(model, data.training_data().train)
    test = data.scoring_data("test")
    raw = model.predict(test.X)
    metric = project.registry.lookup("evaluation", request.trainer.optimize).create()
    assert metric(test.y, raw.value) == pytest.approx((test.y - raw.value).abs().mean())
    model.save(memory_files)
    restored = project.load_pipeline(memory_files)
    pd.testing.assert_frame_equal(restored.predict(test.X).fields, raw.fields, check_exact=True)


def test_plan_in_fresh_interpreter_without_templates(example_project):
    import subprocess

    marker = example_project / "mlproject.yaml"
    data = yaml.safe_load(marker.read_text())
    del data["components"]
    marker.write_text(yaml.safe_dump(data))
    path = example_project / "templates/example.regression.yaml"
    with path.open("a") as stream:
        stream.write("evaluation: {metrics: [{name: mae}]}\ntrainer: {strategy: {optimize: mae}}\n")
    project = open_project(example_project)
    plan = project.plan("example.regression")
    dataset = load_dataset(plan.request.dataset)
    payload = plan.execution_plan(dataset)
    project.templates.rename(example_project / "templates-hidden")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import json, sys
from machine_learning_lib.config import open_project
from machine_learning_lib.data import load_dataset
from machine_learning_lib.training import Trainer

project = open_project(".")
plan = json.load(sys.stdin)
request = project.restore_request(plan)
model = project.build_pipeline(request)
assert "sklearn" not in sys.modules
dataset = load_dataset(request.dataset)
assert dataset.membership_digest == plan["membership"]
assert dataset.snapshot_digest == plan["snapshot"]
Trainer(request.trainer).fit_in_place(model, dataset.training_data().train)
assert len(model.predict(dataset.scoring_data("test").X).value) == 4
""",
        ],
        cwd=example_project,
        input=json.dumps(payload),
        text=True,
        check=True,
    )

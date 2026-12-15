import subprocess
import sys
from importlib import import_module
from shutil import copytree, ignore_patterns

import pytest
import yaml

from machine_learning_lib.config import ConfigError, open_project
from machine_learning_lib.registry import RegistryError


def category(project, kind, code):
    folder = project.root / "src/example_ml" / f"{kind}s"
    folder.mkdir(exist_ok=True)
    (folder / "__init__.py").write_text(code)
    return folder


def test_separate_catalogs_preimport_and_reopen(project, monkeypatch):
    first = import_module("example_ml.postprocessors").ExpectedUnits
    root = copytree(project.root, project.root.parent / "second", ignore=ignore_patterns("__pycache__"))
    (root / "src/example_ml").rename(root / "src/second_ml")
    module = root / "src/second_ml/postprocessors/units.py"
    module.write_text(module.read_text().replace("2.0", "4.0"))
    marker = root / "mlproject.yaml"
    marker.write_text(
        marker.read_text()
        .replace("example_ml", "second_ml")
        .replace("project_name: example", "project_name: second")
    )
    monkeypatch.syspath_prepend(str(root / "src"))
    second = open_project(root)
    other = import_module("second_ml.postprocessors").ExpectedUnits
    assert other is not first
    assert (first().units_per_sale, other().units_per_sale) == (2.0, 4.0)
    for handle, symbol in [
        (open_project(project.root), first),
        (second, other),
        (project, first),
        (second, other),
        (open_project(project.root), first),
    ]:
        plan = handle.plan("example.baseline")
        assert plan.request.project_name == handle.root.name
        assert plan.request.dataset.uri == handle.root / "data/rows.parquet"
        assert plan.components["pipeline.postprocessors.0.name"].symbol is symbol


def test_lookup_for_inference_and_fresh_instances(project):
    transform = project.registry.lookup("postprocessor", "expected_units")
    assert transform.create() is not transform.create()
    assert transform.create(units_per_sale=4).units_per_sale == 4
    assert "example_ml.evaluators" not in sys.modules
    assert {(e.kind, e.name) for e in project.registry.components() if not e.builtin} == {
        ("postprocessor", "expected_units"),
        ("evaluator", "unit_errors"),
    }


def test_local_builtins_without_consumer(project):
    path = project.root / "mlproject.yaml"
    data = yaml.safe_load(path.read_text())
    del data["components"]
    path.write_text(yaml.safe_dump(data))
    registry = open_project(project.root).registry
    entry = registry.lookup("estimator", "logistic_regression")
    assert entry.validate({"C": 2}) == {"C": 2.0}
    assert "example_ml" not in sys.modules


def test_explicit_exports_only_and_fresh_process(project):
    category_path = category(
        project,
        "metric",
        """
from . import helpers
from .helpers import hidden as _private
def ordinary(): pass
""",
    )
    (category_path / "helpers.py").write_text("""
from machine_learning_lib import register
@register.metric("hidden", input="value", direction="min")
def hidden(actual, predicted):
    return 1.0
""")
    import_module("example_ml.metrics.helpers")
    assert not any(not e.builtin for e in project.registry.components("metric"))
    with pytest.raises(RegistryError, match="example_ml/metrics/__init__.py"):
        project.registry.lookup("metric", "hidden")
    (category_path / "__init__.py").write_text("from .helpers import hidden\n")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
sys.path.insert(0, "src")
from machine_learning_lib.config import open_project
metric = open_project(".").registry.lookup("metric", "hidden")
assert metric.create()([], []) == 1.0
""",
        ],
        cwd=project.root,
        check=True,
    )


def test_subclass_does_not_inherit_registration(project):
    category(
        project,
        "postprocessor",
        """
from .units import ExpectedUnits as _Base
class Other(_Base): pass
""",
    )
    assert all(entry.builtin for entry in project.registry.components("postprocessor"))


def test_duplicate_aliases_report_both_paths(project):
    category(
        project,
        "postprocessor",
        """
from .units import ExpectedUnits
from machine_learning_lib import register
@register.postprocessor("expected_units")
class Other(ExpectedUnits): pass
""",
    )
    for _ in range(2):
        with pytest.raises(
            RegistryError, match="duplicate alias.*units.ExpectedUnits.*postprocessors.Other"
        ):
            project.registry.lookup("postprocessor", "expected_units")


def test_evaluation_is_a_shared_namespace(project):
    category(
        project,
        "metric",
        """
from machine_learning_lib import register
@register.metric("unit_errors", input="value", direction="min")
def error(actual, predicted): return 0.
""",
    )
    with pytest.raises(RegistryError, match="metrics.error.*evaluators.units.UnitErrors"):
        project.registry.lookup("evaluator", "unit_errors")


@pytest.mark.parametrize(
    ("kind", "code", "pattern"),
    [
        ("sampler", '@register.estimator("wrong")\nclass Wrong: pass', "estimator, expected sampler"),
        ("estimator", '@register.estimator("bad")\nclass Wrong: pass', "concrete Estimator"),
        (
            "metric",
            '@register.metric("bad", input="value", direction="min")\ndef bad(actual): pass',
            "incompatible signature",
        ),
        (
            "metric",
            '@register.metric("bad", input="value", direction="up")\ndef bad(a, b): pass',
            "direction",
        ),
    ],
)
def test_bad_declarations(project, kind, code, pattern):
    category(project, kind, "from machine_learning_lib import register\n" + code)
    with pytest.raises(RegistryError, match=pattern):
        project.registry.components(kind)


def test_broken_category_import_is_not_treated_as_absent(project):
    category(project, "sampler", "import nonexistent_example_dependency")
    with pytest.raises(ModuleNotFoundError, match="nonexistent_example_dependency") as error:
        project.registry.components("sampler")
    assert "example_ml.samplers" in str(error.value.__notes__)


ESTIMATORS = """
from machine_learning_lib import Estimator, register
from machine_learning_lib.types import Capabilities
@register.estimator("cpu")
class CPU(Estimator):
    capabilities = Capabilities(frozenset({"binary"}), frozenset({"probability"}), 1)
    def __init__(self, depth: int = 1): self.depth = depth
    def fit(self, batch, *, context): pass
    def predict(self, batch): pass
    def save(self, writer): pass
    @classmethod
    def load(cls, reader): pass

@register.estimator("network", dependency="example_missing_torch")
class Network(CPU): pass
"""


def test_optional_dependencies_and_weights_checked_only_on_selection(project):
    category(project, "estimator", ESTIMATORS)
    entry = project.registry.lookup("estimator", "cpu")
    assert entry.create(depth=3).depth == 3
    with pytest.raises(RegistryError, match="sample weights"):
        entry.validate({}, sample_weight=True)
    with pytest.raises(RegistryError, match="Network.*example_missing_torch"):
        project.registry.lookup("estimator", "network")


def test_builtin_collision(project):
    category(project, "estimator", ESTIMATORS.replace('"cpu"', '"logistic_regression"'))
    with pytest.raises(RegistryError, match="built-in.*logistic_regression.*estimators.CPU"):
        project.registry.lookup("estimator", "logistic_regression")


def test_component_replacement_null_and_metric_direction(project):
    category(project, "estimator", ESTIMATORS)
    category(
        project,
        "metric",
        """
from machine_learning_lib import register
@register.metric("custom", input="probability", direction="max")
def custom(actual, predicted): return 1.
""",
    )
    child = project.templates / "child.yaml"
    child.write_text("""extends: example.baseline.yaml
profile: local
model_name: child
pipeline:
  estimator: {name: cpu, parameters: {depth: 3}}
  postprocessors: null
evaluation:
  metrics: [{name: custom}]
trainer:
  strategy: {optimize: custom, direction: null}
""")
    plan = project.plan("child")
    assert plan.request.trainer.direction == "max"
    assert plan.request.pipeline.estimator.parameters == {"depth": 3}
    assert plan.request.pipeline.postprocessors == ()
    assert "pipeline.estimator.parameters.C" not in plan.sources
    child.write_text(child.read_text().replace("name: custom", "name: unit_errors"))
    with pytest.raises(ConfigError, match="requires.*value"):
        project.resolve("child")


def test_explicit_task_uses_its_own_options(project):
    category(
        project,
        "task",
        """
from machine_learning_lib import Task, register
@register.task("check")
class Check(Task):
    def run(self, ctx): pass
""",
    )
    with (project.templates / "example.baseline.yaml").open("a") as stream:
        stream.write("  check: {score_on: validation}\n")
    request = project.resolve("example.baseline", task="check")
    assert request.task == "check"
    assert request.options.score_on == "validation"
    assert not request.options.outputs
    assert project.resolve("example.baseline").task == "train"


def test_same_score_cannot_have_two_producers(project):
    category(
        project,
        "metric",
        """
from machine_learning_lib import register
@register.metric("units_mae", input="value", direction="min")
def error(actual, predicted): return 0.
""",
    )
    with (project.templates / "base.yaml").open("a") as stream:
        stream.write("    - name: units_mae\n")
    with pytest.raises(ConfigError, match="base.yaml.*duplicate score 'units_mae'"):
        project.resolve("example.baseline")


def test_duplicate_builtin_exports_fail_before_construction(monkeypatch):
    from machine_learning_lib import register
    from machine_learning_lib.pipeline.estimators import sklearn
    from machine_learning_lib.registry import Registry

    @register.estimator("logistic_regression")
    class Duplicate(sklearn.LogisticRegression):
        pass

    monkeypatch.setattr(sklearn, "Duplicate", Duplicate, raising=False)
    with pytest.raises(RegistryError, match="duplicate alias.*logistic_regression.*Duplicate"):
        Registry().lookup("estimator", "logistic_regression")

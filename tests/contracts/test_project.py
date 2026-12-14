import subprocess
import sys
from dataclasses import FrozenInstanceError

import pytest
import yaml

from machine_learning_lib import Evaluator, Postprocessor, register


def test_core_import_without_consumers_or_sdks(tmp_path):
    subprocess.run(
        [sys.executable, "-I", "-c", """
import sys

class BlockOptional:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {
            'example_ml', 'fortify_machine_learning', 'pcfactory_ml',
            'torch', 'sklearn', 'wandb', 'boto3', 'botocore', 'sagemaker',
        }:
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockOptional())
import machine_learning_lib
"""],
        check=True, cwd=tmp_path,
    )


def test_request_matches_fixture(example_project, example_request):
    marker = yaml.safe_load((example_project / "mlproject.yaml").read_text())
    templates = example_project / marker["templates"]
    request = example_request
    child = yaml.safe_load((templates / f"{request.model_name}.yaml").read_text())
    base = yaml.safe_load((templates / child["extends"]).read_text())
    assert marker["project_name"] == request.project_name
    assert marker["components"]["package"] == request.components_package
    assert marker["profiles"][child["profile"]] == {"backend": request.backend, **request.resources}
    assert child["tasks"][request.task]["outputs"] == request.options.outputs
    assert base["problem"] == request.problem
    assert example_project / base["dataset"]["source"]["uri"] == request.dataset.uri
    assert base["pipeline"]["estimator"]["name"] == request.pipeline.estimator.name
    assert base["trainer"]["strategy"]["optimize"] == request.trainer.optimize


def test_category_exports(example_request, example_components):
    ExpectedUnits, UnitErrors = example_components

    assert issubclass(ExpectedUnits, Postprocessor)
    assert issubclass(UnitErrors, Evaluator)
    transform = example_request.pipeline.postprocessors[0]
    metric = example_request.evaluation[0]
    assert register.declaration(ExpectedUnits) == register.Declaration("postprocessor", transform.name, {})
    assert register.declaration(UnitErrors) == register.Declaration("evaluator", metric.name, {})
    assert UnitErrors.produces == {example_request.trainer.optimize: example_request.trainer.direction}

    class Derived(ExpectedUnits):
        pass

    assert register.declaration(Derived) is None


def test_decorator_preserves_identity_and_freezes_options():
    def score(actual, predicted):
        return 1.0

    decorated = register.metric("score", input="value", direction="min")(score)
    assert decorated is score
    declaration = register.declaration(score)
    assert declaration.options == {"input": "value", "direction": "min"}
    with pytest.raises(TypeError):
        declaration.options["input"] = "probability"
    with pytest.raises(FrozenInstanceError):
        declaration.name = "other"

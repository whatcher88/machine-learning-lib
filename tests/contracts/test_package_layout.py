"""Keep discovery and author-facing imports separate from implementation code."""

import ast
import subprocess
import sys
from pathlib import Path

import machine_learning_lib as ml


def test_initializers_only_document_and_export():
    package = Path(ml.__file__).parent
    tests = Path(__file__).parents[1]
    violations = []
    for root in (package, tests):
        for path in root.rglob("__init__.py"):
            module = ast.parse(path.read_text())
            for index, node in enumerate(module.body):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                if (
                    index == 0
                    and isinstance(node, ast.Expr)
                    and ast.get_docstring(module) is not None
                ):
                    continue
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "__all__"
                    and isinstance(node.value, (ast.List, ast.Tuple))
                    and all(
                        isinstance(v, ast.Constant) and isinstance(v.value, str)
                        for v in node.value.elts
                    )
                ):
                    continue
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not violations, f"Move implementation into named modules: {violations}"


def test_concrete_estimators_stay_in_framework_packages():
    for name in ml.__all__:
        symbol = getattr(ml, name)
        if isinstance(symbol, type) and issubclass(symbol, ml.Estimator):
            assert symbol is ml.Estimator, name


def test_discovery_without_optional_frameworks(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
class BlockFrameworks:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'catboost','xgboost','lightgbm','torch'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockFrameworks())
from machine_learning_lib.registry import Registry
names = {e.name for e in Registry().components("estimator")}
assert {'ft_transformer','tabular_mlp','catboost_classifier','xgboost_regressor',
        'random_forest_classifier','lightgbm_classifier'} <= names
""",
        ],
        cwd=tmp_path,
        check=True,
    )


def test_segments_is_the_function_and_not_the_module_of_its_name():
    assert "segments" in ml.__all__ and callable(ml.segments)

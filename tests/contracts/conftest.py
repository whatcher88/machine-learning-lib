import sys

import pytest


@pytest.fixture
def example_components(example_project, monkeypatch):
    """Keep each temporary package out of the next test's import cache."""
    monkeypatch.syspath_prepend(str(example_project / "src"))
    before = set(sys.modules)
    try:
        from example_ml.postprocessors import ExpectedUnits
        from example_ml.evaluators import UnitErrors

        yield ExpectedUnits, UnitErrors
    finally:
        for name in set(sys.modules) - before:
            if name == "example_ml" or name.startswith("example_ml."):
                sys.modules.pop(name, None)
